"""Use the original temporal train/test split with the shared LSTM + U-Net trainer."""

from train_spatial_residual_005deg import main


if __name__ == "__main__":
    main(default_task="temporal")
