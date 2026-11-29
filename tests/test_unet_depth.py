import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import train

# Small model so the forward passes stay fast on CPU.
SMALL = dict(base_channels=2, gen_transformer_dim=4, gen_transformer_layers=1,
             gen_transformer_heads=1, gen_transformer_mlp_ratio=1, device="cpu")

# state_dict prefixes of the original hard-coded 4-level generator.
LEGACY_PREFIXES = {"enc1", "enc2", "enc3", "enc4", "bottleneck_conv",
                   "transformer_bottleneck", "dec4", "dec3", "dec2", "dec1", "final"}


class UNetDepthTests(unittest.TestCase):
    def test_output_length_matches_input_for_each_depth(self):
        # 8 s at 130 Hz = 1040 = 16 * 65 -> depths 1..4 are valid.
        ppg = torch.randn(2, 1, 1040)
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                generator = train.PPGtoECGGenerator(train.ModelConfig(num_unet_layers=depth, **SMALL))
                generator.eval()
                with torch.no_grad():
                    self.assertEqual(generator(ppg).shape, ppg.shape)
                self.assertEqual({k.split(".")[0] for k in generator.state_dict()},
                                 {f"enc{i}" for i in range(1, depth + 1)}
                                 | {f"dec{i}" for i in range(1, depth + 1)}
                                 | {"bottleneck_conv", "transformer_bottleneck", "final"})

    def test_deeper_unet_works_when_window_divides(self):
        # 1024 samples (8 s at 128 Hz) divide by 2^6.
        cfg = train.ModelConfig(num_unet_layers=6, sampling_rate=128, **SMALL)
        generator = train.PPGtoECGGenerator(cfg)
        generator.eval()
        with torch.no_grad():
            self.assertEqual(generator(torch.randn(1, 1, 1024)).shape, (1, 1, 1024))
        # Channels are capped at base * 8 for levels below the fourth.
        self.assertEqual(train.unet_level_channels(2, 6), [2, 4, 8, 16, 16, 16])

    def test_window_not_divisible_by_depth_is_rejected_by_config(self):
        with self.assertRaisesRegex(ValueError, r"not divisible by 2\^5.*\[1, 2, 3, 4\]"):
            train.ModelConfig(num_unet_layers=5)  # 1040 % 32 != 0

    def test_invalid_depth_values_are_rejected(self):
        for value in (0, -1, 2.0, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train.ModelConfig(num_unet_layers=value)

    def test_too_many_bottleneck_tokens_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            train.check_unet_window(1040, 1, max_tokens=100)  # 1040 / 2 = 520 tokens
        train.check_unet_window(1040, 4, max_tokens=65)  # exactly at the limit is fine

    def test_forward_rejects_input_length_not_divisible_by_depth(self):
        generator = train.PPGtoECGGenerator(train.ModelConfig(num_unet_layers=4, **SMALL))
        with self.assertRaisesRegex(ValueError, "not divisible"):
            generator(torch.randn(1, 1, 1000))

    def test_depth_four_keeps_legacy_checkpoint_layout(self):
        generator = train.PPGtoECGGenerator(train.ModelConfig(num_unet_layers=4, base_channels=8))
        state = generator.state_dict()
        self.assertEqual({k.split(".")[0] for k in state}, LEGACY_PREFIXES)
        # Original channel layout for base=8: 1->8->16->32->64, decoder back to 8.
        self.assertEqual(state["enc4.conv.block.0.weight"].shape[:2], (64, 32))
        self.assertEqual(state["bottleneck_conv.block.0.weight"].shape[:2], (64, 64))
        self.assertEqual(state["dec4.up.weight"].shape[:2], (64, 32))
        self.assertEqual(state["dec1.conv.block.0.weight"].shape[:2], (8, 16))


if __name__ == "__main__":
    unittest.main()
