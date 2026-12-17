"""Half template-diverse recall (synth_recall), half aggregation (synth_aggregation)."""
import synth_recall, synth_aggregation
def make_synth(chunk, rng, tok, **kw):
    return (synth_recall if rng.random() < 0.5 else synth_aggregation).make_synth(chunk, rng, tok, **kw)
