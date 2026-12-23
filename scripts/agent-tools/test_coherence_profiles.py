import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coherence_profiles import resolve_sampling


class CoherenceProfileTests(unittest.TestCase):
    def test_qwythos_card_candidate(self):
        result = resolve_sampling('Qwythos-Heretic-Q4.gguf', {'temp': '0', 'top-p': '.95'}, 'model-card')
        self.assertEqual(result['requested_fields']['temperature'], .6)
        self.assertEqual(result['requested_fields']['top_k'], 20)
        self.assertEqual(result['requested_fields']['repeat_penalty'], 1.05)

    def test_qwen35_presence_is_isolated(self):
        baseline = resolve_sampling('PINQWEN-3.5.gguf', {}, 'model-card')
        arm = resolve_sampling('PINQWEN-3.5.gguf', {}, 'qwen35-presence-10')
        self.assertEqual(baseline['requested_fields']['presence_penalty'], 0)
        self.assertEqual(arm['requested_fields']['presence_penalty'], 1)
        self.assertEqual(arm['requested_fields']['temperature'], .6)

    def test_qwen25_and_glm_candidate_profiles(self):
        qwen = resolve_sampling('Qwen2.5-Instruct.gguf', {}, 'model-card')['requested_fields']
        glm = resolve_sampling('glm-4-9b-chat.gguf', {}, 'model-card')['requested_fields']
        self.assertEqual((qwen['temperature'], qwen['top_p'], qwen['repeat_penalty']), (.7, .8, 1.05))
        self.assertEqual((glm['temperature'], glm['top_p']), (.8, .8))

    def test_mellum_and_moonbeam2_profiles(self):
        mellum = resolve_sampling('Mellum2.1-12B-A2.5B-Thinking-Q6_K.gguf', {}, 'model-card')['requested_fields']
        moon = resolve_sampling('Moon-Beam-2-8B-A1B-GGUF-Preview-Checkpoint-1-Q8_0.gguf', {}, 'model-card')
        self.assertEqual((mellum['temperature'], mellum['top_p'], mellum['top_k']), (.6, .95, 20))
        self.assertEqual((moon['requested_fields']['temperature'], moon['requested_fields']['top_p'], moon['requested_fields']['top_k']), (1.0, .95, 20))
        self.assertIn('single-pass', moon['source'])

    def test_lfm_and_fablevibes_profiles(self):
        lfm = resolve_sampling('LFM2.5-8B-A1B-Q8_0.gguf', {}, 'model-card')['requested_fields']
        turbo = resolve_sampling('LFM2.5-Qwen3.8-Turbo-Brilliance-Q8_0.gguf', {}, 'model-card')['requested_fields']
        fable = resolve_sampling('Qwen3.6-14B-A3B-FableVibes-Q5_K_M.gguf', {}, 'model-card')['requested_fields']
        self.assertEqual((lfm['temperature'], lfm['top_k'], lfm['repeat_penalty']), (.2, 80, 1.05))
        self.assertEqual((turbo['temperature'], turbo['top_p'], turbo['top_k'], turbo['min_p']), (.2, .95, 64, .05))
        self.assertEqual((fable['temperature'], fable['top_p'], fable['top_k']), (1.0, .95, 20))

    def test_moonbeam1_without_guidance_keeps_preset(self):
        result = resolve_sampling('Moon-Beam-8B-A1B-Q8_0.gguf', {'temp': '.23'}, 'model-card')
        self.assertEqual(result['requested_fields']['temperature'], .23)
        self.assertIn('no verified sampler guidance', result['source'])

    def test_preset_arm_is_unchanged_and_wrong_family_rejected(self):
        flags = {'temp': '0.17', 'top-p': '.81', 'top-k': '33', 'repeat-penalty': '1.02'}
        result = resolve_sampling('PINQWEN.gguf', flags, 'preset')
        self.assertEqual(result['requested_fields']['temperature'], .17)
        self.assertEqual(result['requested_fields']['top_p'], .81)
        with self.assertRaises(ValueError):
            resolve_sampling('Qwen2.5.gguf', flags, 'qwen35-presence-05')


if __name__ == '__main__':
    unittest.main()
