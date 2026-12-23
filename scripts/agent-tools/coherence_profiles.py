"""Evidence-backed sampling candidates for controlled workload comparisons."""


def resolve_sampling(model_id: str, preset_flags: dict, arm: str = 'preset') -> dict:
    values = {
        'temperature': float(preset_flags.get('temp', 0)),
        'top_p': float(preset_flags.get('top-p', .95)),
        'top_k': int(float(preset_flags.get('top-k', 20))),
        'min_p': float(preset_flags.get('min-p', 0)),
        'repeat_penalty': float(preset_flags.get('repeat-penalty', 1)),
        'presence_penalty': float(preset_flags.get('presence-penalty', 0)),
        'frequency_penalty': float(preset_flags.get('frequency-penalty', 0)),
    }
    name = model_id.lower()
    is_qwythos = 'qwythos' in name or 'heretic' in name
    is_qwen35 = 'qwen3.5' in name or 'pinqwen' in name
    is_mellum = 'mellum' in name
    is_moonbeam2 = 'moon-beam-2' in name or 'moonbeam-2' in name
    is_moonbeam1 = 'moon-beam-8b-a1b' in name or 'moonbeam-8b-a1b' in name
    is_lfm25 = 'lfm2.5' in name or 'lfm2-5' in name
    is_qwen36 = 'qwen3.6' in name or 'qwen36' in name
    source = 'saved_model_preset'
    if arm == 'model-card':
        if is_qwythos:
            values.update(temperature=.6, top_p=.95, top_k=20, repeat_penalty=1.05)
            source = 'Qwythos model-card candidate; not workload-qualified'
        elif is_qwen35:
            values.update(temperature=.6, top_p=.95, top_k=20, repeat_penalty=1.0, presence_penalty=0.0)
            source = 'Qwen3.5 precise-coding model-card candidate; not workload-qualified'
        elif 'qwen2.5' in name:
            values.update(temperature=.7, top_p=.8, top_k=20, repeat_penalty=1.05)
            source = 'Qwen2.5 generation-config candidate; not workload-qualified'
        elif 'glm-' in name:
            values.update(temperature=.8, top_p=.8)
            source = 'GLM generation-config candidate; unspecified fields retained from preset'
        elif is_mellum:
            values.update(temperature=.6, top_p=.95, top_k=20)
            source = 'Mellum 2.1 model-card candidate; unspecified fields retained from preset'
        elif is_moonbeam2:
            values.update(temperature=1.0, top_p=.95, top_k=20)
            source = 'Moon-Beam 2 GGUF model-card candidate; single-pass artifacts remain unqualified for looped-model behavior'
        elif is_moonbeam1:
            source = 'Moon-Beam 8B A1B has no verified sampler guidance recorded; saved preset retained'
        elif is_lfm25:
            values.update(temperature=.2, top_k=80, repeat_penalty=1.05)
            if 'turbo-brilliance' in name or 'qwen3.8' in name:
                values.update(temperature=.2, top_p=.95, top_k=64, min_p=.05)
                source = 'DavidAU derivative-card candidate; author lists a temperature range, so 0.2 is inherited from LFM2.5 guidance and is not workload-qualified'
            else:
                source = 'LFM2.5 model-card/generation-config candidate inherited by derivative; not workload-qualified'
        elif is_qwen36 and ('fablevibes' in name or 'fable-vibes' in name):
            values.update(temperature=1.0, top_p=.95, top_k=20)
            source = 'Qwen3.6 FableVibes generation-config candidate; unspecified fields retained from preset'
        else:
            source = 'No verified model-specific sampler guidance; saved preset retained'
    elif arm in ('qwen35-presence-05', 'qwen35-presence-10'):
        if not is_qwen35:
            raise ValueError('Qwen3.5 presence-penalty arms require a Qwen3.5 derivative model')
        values.update(temperature=.6, top_p=.95, top_k=20, repeat_penalty=1.0,
                      presence_penalty=.5 if arm.endswith('05') else 1.0)
        source = 'Qwen3.5 precise-coding profile with isolated presence-penalty comparison; not workload-qualified'
    elif arm != 'preset':
        raise ValueError('Unknown sampling arm: ' + arm)
    return {'arm': arm, 'source': source, 'requested_fields': values,
            'engine_applied_values': 'not independently exposed by this OpenAI-compatible endpoint; request payload is journaled'}
