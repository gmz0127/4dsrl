from srl_mpc.configure import Project_Root
from srl_mpc.training import Trainer

if __name__ == "__main__":

    env_config = Project_Root / "training" / "config" / "env.yaml"
    controller_config = Project_Root / "training" / "config" / "controller.yaml"
    train_config = Project_Root / "training" / "config" / "train.yaml"

    trainer = Trainer.from_config(env_config, controller_config, train_config)

    trainer.start()
