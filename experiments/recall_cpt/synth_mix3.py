"""Equal parts: template-diverse recall, aggregation, chains + dense tables."""
import synth_recall, synth_aggregation, synth_chains_tables
def make_synth(chunk, rng, tok, **kw):
    r = rng.random()
    return (synth_recall if r < 1 / 3 else synth_aggregation if r < 2 / 3 else synth_chains_tables).make_synth(chunk, rng, tok, **kw)
