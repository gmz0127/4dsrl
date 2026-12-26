import torch
from torch import nn
import numpy as np
import math

class EnvPredictor(nn.Module):
    def __init__(self, MAX_NIEHBOR_NUM=10, EGO_DIM=3, OBS_DIM=7, OBS_PRED_DIM=4, ACTION_DIM=2):
        super(EnvPredictor, self).__init__()

        self.max_niehbor_num = MAX_NIEHBOR_NUM
        self.robot_dim = EGO_DIM    # [xi, yi, theta]
        self.obs_dim = OBS_DIM          # [xji, yji, vx, vy, ujix, ujiy, dji] position and GSF
        self.obs_pred_dim = OBS_PRED_DIM # predict next obs state of [xij, yji, vx, vy]
        self.action_dim = ACTION_DIM    # [v, w]

        encoder_out_dim = 32
        encoder_hidden_dim = 64
        gru_out_dim = 64

        # Model 1 :Obstacle Encoder
        self.obs_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, encoder_hidden_dim),
            nn.LayerNorm(encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(encoder_hidden_dim, encoder_out_dim)
        )
        self.obs_gru = nn.GRU(encoder_out_dim, gru_out_dim, batch_first=True)

        # Model 2 :Robot Encoder
        self.robot_encoder = nn.Sequential(
            nn.Linear(self.robot_dim, encoder_hidden_dim),
            nn.LayerNorm(encoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(encoder_hidden_dim, encoder_out_dim)
        )
        self.robot_gru = nn.GRU(encoder_out_dim+self.action_dim, gru_out_dim, batch_first=True)

        # Model 3 :Self-Attention: Get the interactive feature of the enviroment
        fusion_dim = 64
        self.attention_fusion = AgentSelfAttension(gru_out_dim, fusion_dim)

        # Model 4 :Robot Decoder
        self.robot_decoder = nn.Sequential(
            nn.Linear(fusion_dim + gru_out_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, self.robot_dim)
        )
        # Model 5 :Obstacle Decoder
        self.obstacle_decoder = nn.Sequential(
            nn.Linear(fusion_dim + gru_out_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, self.obs_pred_dim)
        )


    def forward(self, robot_tensor:torch.tensor, obs_tensor:torch.tensor, r_action_tensor:torch.tensor):
        """
            robot_states: [B, 1, T, 3],
                each robot's input state:[x, y, theta]
            obs_states:   [B, M, T, 7],
                each obstacle's input state:[p_x, p_y, vx, vy, gsf_ux, gsf_uy, gsf_d]
                p_x and p_y is relative to the robot's coordinates
            r_action: [B, 1, T, 2]

            robot_states pred: [B, 1, 3],
                each robot's predicted state:[∆x, ∆y, ∆theta]
            obs_state pred:[B, M, 4]
                each obstacle's predicted state:[p_x, p_y, ∆vx, ∆vy]

            B: batch size
            N: robot number
            M: obstacle number
            T: history length
        """
        # Checking the shape
        B, N, T, _ = robot_tensor.shape
        B2, M, T2, _ = obs_tensor.shape

        assert B == B2
        assert T == T2

        # [B, 1, T, 6] -> [B, 1, T, 32+2]
        s = self.robot_encoder(robot_tensor)
        robot_gru_in = torch.cat([s, r_action_tensor],dim=3)
        # [B, 1, T, 32+2] -> [B, T, 32+2]
        robot_gru_in = robot_gru_in.reshape(B*N, T, -1)
        # [B, T, 32+2] -> [1, B, 64]
        _, h_n_r = self.robot_gru(robot_gru_in)
        # [1, B, 64] -> [B, 1, 64]
        h_n_r = h_n_r.reshape(B, N, -1)

        # [B, M, T, 7]->[B, M, T, 32]
        obs_gru_in = self.obs_encoder(obs_tensor)
        # [B, M, T, 32] -> [B*M, T, 32]
        obs_gru_in = obs_gru_in.reshape(B * M, T, -1)
        # [B*M, T, 32] -> [1, B*M, 64]
        _, h_n_o = self.obs_gru(obs_gru_in)
        # [1, B*M, 64] -> [B, M, 64]
        h_n_o = h_n_o[-1].reshape(B, M, -1)

        # [B, M+1, 64]
        all_h = torch.cat(
            [h_n_r, h_n_o], dim=1
        )

        # [B, M+1, 64]
        interaction_feature, attention_weights = self.attention_fusion(all_h)

        # fusing interactive feature and state feature
        fusion_feature = torch.cat([all_h, interaction_feature],dim=-1) # [B, M+1, 64+64]
        r_fusion_feature = fusion_feature[:, 0, :]
        o_fusion_feature = fusion_feature[:, 1:, :]

        # [B, 1, 3]
        r_pred = self.robot_decoder(r_fusion_feature).unsqueeze(1)
        # [B, M, 4]
        o_pred = self.obstacle_decoder(o_fusion_feature)

        return r_pred, o_pred, attention_weights


class AgentSelfAttension(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=64):
        super(AgentSelfAttension, self).__init__()

        self.hidden_dim = hidden_dim

        self.q_linear = nn.Linear(input_dim, hidden_dim)
        self.k_linear = nn.Linear(input_dim, hidden_dim)
        self.v_linear = nn.Linear(input_dim, hidden_dim)
        self.attn_norm = nn.LayerNorm(hidden_dim)

        ffn_h_dim = 4 * hidden_dim
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_h_dim),
            nn.ReLU(),
            nn.Linear(ffn_h_dim, hidden_dim)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        # Shape is (batch_size, M+1, input_dim)
        batch_size, agents, _ = x.shape

        # Self-Attention
        # (batch_size, M+1, hidden_dim)
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        # (batch_size, M+1, M+1)
        scores = torch.bmm(Q, K.transpose(1, 2))
        scores = scores / math.sqrt(self.hidden_dim)
        attention_weights = nn.functional.softmax(scores, dim=-1)

        # (batch_size, M+1, hidden_dim)
        attention_output = torch.bmm(attention_weights, V)

        # Residual + LayerNorm
        attention_norm = self.attn_norm(x + attention_output)

        ffn_output = self.ffn(attention_norm)
        ffn_norm = self.ffn_norm(attention_norm + ffn_output)

        return ffn_norm, attention_weights


if __name__ == "__main__":

    B = 4
    M = 5
    T = 5

    test_predictor = EnvPredictor()

    robot_states = torch.randn(B, 1, T, 6)
    obs_states = torch.randn(B, M, T, 7)
    r_action = torch.randn(B, 1, 3)

    r_pred, o_pred, attention_weights = test_predictor(
        robot_states,
        obs_states,
        r_action
    )

    print("Robot prediction:", r_pred.shape)
    print("Obstacle prediction:", o_pred.shape)
    print("Attention weights:", attention_weights.shape)