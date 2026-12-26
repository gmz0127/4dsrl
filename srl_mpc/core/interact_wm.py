import torch
from torch import nn
import numpy as np
import math
import time
class EnvPredictor(nn.Module):
    def __init__(self, MAX_NIEHBOR_NUM=10, EGO_DIM=5, OBS_DIM=4, OBS_PRED_DIM=4, EGO_PRE_DIM=3, ACTION_DIM=2, GEO_DIM=5):
        super(EnvPredictor, self).__init__()

        self.max_niehbor_num = MAX_NIEHBOR_NUM
        self.robot_dim = EGO_DIM    # [xi, yi, theta, v, w]
        self.obs_dim = OBS_DIM          # [xj, yj, vx, vy]
        self.geo_dim = GEO_DIM      # [p_xij, p_yij, u_xij, u_yij, dij]

        self.robot_pred_dim = EGO_PRE_DIM   # predict next state of [∆x, ∆y, ∆theta]
        self.obs_pred_dim = OBS_PRED_DIM # predict next obs state of [∆x, ∆y, ∆vx, ∆vy]
        self.action_dim = ACTION_DIM    # [v, w]

        encoder_hidden_dim = 64
        encoder_out_dim = 32
        gru_out_dim = 64

        attention_dim = 64

        decoder_hidden_dim = 256
        decoder_hidden_dim_2 = 128
        self.robot_h = None
        self.obs_h = None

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
        self.robot_gru = nn.GRU(encoder_out_dim, gru_out_dim, batch_first=True)

        # Model 3 :Self-Attention: Get the interactive feature of the enviroment
        self.attention_fusion = AgentSelfAttension(gru_out_dim, attention_dim)

        # Model 4 :Robot Decoder
        self.robot_decoder = nn.Sequential(
            nn.Linear(attention_dim + gru_out_dim + self.action_dim, decoder_hidden_dim),
            nn.LayerNorm(decoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(decoder_hidden_dim, decoder_hidden_dim_2),
            nn.ReLU(),
            nn.Linear(decoder_hidden_dim_2, self.robot_pred_dim)
        )
        # Model 5 :Obstacle Decoder
        self.obstacle_decoder = nn.Sequential(
            nn.Linear(attention_dim + gru_out_dim, decoder_hidden_dim),
            nn.LayerNorm(decoder_hidden_dim),
            nn.ReLU(),
            nn.Linear(decoder_hidden_dim, decoder_hidden_dim_2),
            nn.ReLU(),
            nn.Linear(decoder_hidden_dim_2, self.obs_pred_dim)
        )

    def forward(self, robot_tensor:torch.tensor, obs_tensor:torch.tensor, r_action_tensor:torch.tensor, geo_h):
        """
            NetWork input:
                Encoder:
                    robot_states: [B, 1, T, 6],
                        each robot's input state:[x, y, theta, v, w, a]
                    obs_states:   [B, M, T, 5],
                        each obstacle's input state:[x, y, vx, vy, a]
                Transformer:
                    gsf_interact:[B, M+1, M+1, 5]
                        gij = [p_xij, p_yij, u_xij, u_yij, dij]
                Decoder:
                    r_action: [B,1 , 2]
                    Controller generate next robot action(Policy and MPC)

            NetWork output:

                robot_states pred: [B, 1, 3],
                    each robot's predicted state:[∆x, ∆y, ∆theta]
                obs_state pred:[B, M, 4]
                    each obstacle's predicted state:[∆x, ∆y, ∆vx, ∆vy]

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

        # Robot Encoder
        # --[B, 1, T, 6] -> [B, 1, T, 32]
        robot_gru_in = self.robot_encoder(robot_tensor)
        # --[B, 1, T, 32] -> [B, T, 32+2]
        robot_gru_in = robot_gru_in.reshape(B*N, T, -1)

        # Robot GRU
        # --[B, T, 32+2] -> [1, B, 64]
        _, h_n_r = self.robot_gru(robot_gru_in)
        # --[1, B, 64] -> [B, 1, 64]
        h_n_r = h_n_r.reshape(B, N, -1)

        # Obs Encoder
        # --[B, M, T, 5]->[B, M, T, 32]
        obs_gru_in = self.obs_encoder(obs_tensor)


        # Obs GRU
        # --[B, M, T, 32] -> [B*M, T, 32]
        obs_gru_in = obs_gru_in.reshape(B * M, T, -1)
        # --[B*M, T, 32] -> [1, B*M, 64]
        _, h_n_o = self.obs_gru(obs_gru_in)
        # [1, B*M, 64] -> [B, M, 64]
        h_n_o = h_n_o[-1].reshape(B, M, -1)

        # Transformer
        # --[B, M+1, 64]
        all_h = torch.cat(
            [h_n_r, h_n_o], dim=1
        )
        # [B, M+1, 64]
        interaction_feature, attention_weights = self.attention_fusion(all_h, geo_h)

        # --fusing interactive feature and state feature
        fusion_feature = torch.cat([all_h, interaction_feature],dim=-1) # [B, M+1, 64+64]
        r_fusion_feature = fusion_feature[:, 0, :]
        r_action_tensor = r_action_tensor.reshape(-1, 2)
        r_decoder_in = torch.cat([r_fusion_feature, r_action_tensor], dim=-1)
        o_decoder_in = fusion_feature[:, 1:, :] # [B, M, 64+64]

        # Decoder
        # [B, 1, 3]
        r_pred = self.robot_decoder(r_decoder_in).unsqueeze(1)
        # [B, M, 4]
        o_pred = self.obstacle_decoder(o_decoder_in)

        return r_pred, o_pred, attention_weights


class AgentSelfAttension(nn.Module):
    def __init__(self, input_dim=64, hidden_dim=64, geo_dim=5):
        super(AgentSelfAttension, self).__init__()

        self.hidden_dim = hidden_dim
        self.geo_dim = geo_dim
        geo_out_dim = 32
        geo_hidden_dim = 64

        self.q_linear = nn.Linear(input_dim, hidden_dim)
        self.k_linear = nn.Linear(input_dim, hidden_dim)
        self.v_linear = nn.Linear(input_dim, hidden_dim)

        # Pairwise geometric temporal encoder
        self.geo_h_gru = nn.GRU(geo_dim, geo_out_dim, batch_first=True)
        # Geometric attention bias
        self.geo_h_encoder = nn.Sequential(
            nn.Linear(geo_out_dim, geo_hidden_dim),
            nn.LayerNorm(geo_hidden_dim),
            nn.ReLU(),
            nn.Linear(geo_hidden_dim, 1)
        )

        self.attn_norm = nn.LayerNorm(hidden_dim)


        ffn_h_dim = 4 * hidden_dim
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_h_dim),
            nn.ReLU(),
            nn.Linear(ffn_h_dim, hidden_dim)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)


    def forward(self, x, geo_h):
        # x: (batch_size, M+1, input_dim) geo_h:(b, M+1, M+1, H, 5)
        batch_size, agents, _ = x.shape
        b, _, _, H, geo_dim = geo_h.shape

        # Self-Attention
        # --(batch_size, M+1, hidden_dim)
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)


        geo_h = geo_h.reshape(-1, H, geo_dim)
        # --(1, b* M+1*M+1, 32)
        _, geo_h_gru = self.geo_h_gru(geo_h)
        geo_h_gru = geo_h_gru[-1]
        # --(b, M + 1, M + 1, 32)
        geo_h_gru = geo_h_gru.reshape(b, agents, agents, -1)
        # --(b, M + 1, M + 1, 1)
        geo_scores = self.geo_h_encoder(geo_h_gru).squeeze(-1)

        # (batch_size, M+1, M+1, 1)
        scores = torch.bmm(Q, K.transpose(1, 2))
        scores = scores / math.sqrt(self.hidden_dim)
        scores = scores + geo_scores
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

    robot_states = torch.randn(B, 1, T, 5)
    obs_states = torch.randn(B, M, T, 4)
    r_action = torch.randn(B, 1, 2)
    geo_h = torch.randn(B, M+1, M+1,T, 5)
    t0 = time.perf_counter()
    r_pred, o_pred, attention_weights = test_predictor(
        robot_states,
        obs_states,
        r_action,
        geo_h
    )
    t1 = time.perf_counter()
    print(f"耗时: {t1 - t0:.3f} s")
    print("Robot prediction:", r_pred.shape)
    print("Obstacle prediction:", o_pred.shape)
    print("Attention weights:", attention_weights.shape)