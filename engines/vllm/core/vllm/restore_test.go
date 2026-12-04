package vllm

import (
	"math"
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// xferPricer prices steps at 100 µs, a CPU-tier transfer at 10 µs a block and a secondary-tier
// job at 1 µs per 1024 bytes.
type xferPricer struct{ FixedPricer }

func (xferPricer) TransferTime(t engine.Transfer) engine.Duration {
	return engine.Duration(10 * t.Blocks)
}

func (xferPricer) TierTransferTime(_ engine.Transfer, bytes int64) engine.Duration {
	return engine.Duration(bytes / 1024)
}

func xferEngine(t *testing.T, extra string) *Engine {
	t.Helper()
	eng, err := Factory{Pricer: func(engine.Spec) (Pricer, error) { return xferPricer{100}, nil }}.New(spec(t, extra))
	if err != nil {
		t.Fatal(err)
	}
	return eng.(*Engine)
}

// reuseFromCPU runs a 96-token prompt a, evicts it from the GPU with a second request, then runs b,
// a's prompt plus 4 tokens, so b's prefix can come only from the offload tiers. It returns the
// tokens b loads from the CPU tier, the first token b prefills and the end of its prefill.
func reuseFromCPU(t *testing.T, e *Engine) (loaded, first, end int) {
	t.Helper()
	a := req("a", 96, 2)
	if err := e.Add(a, 0); err != nil {
		t.Fatal(err)
	}
	_, _, now := runOne(t, e, 5000)
	if err := e.Add(req("xx", 140, 2), now); err != nil {
		t.Fatal(err)
	}
	_, _, now = runOne(t, e, 10)
	b := req("b", 0, 3)
	b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
	if err := e.Add(b, now); err != nil {
		t.Fatal(err)
	}
	first = -1
	for steps := 0; steps < 1000 && e.s.HasRequests(); steps++ {
		batch, err := e.Schedule(now)
		if err != nil {
			t.Fatal(err)
		}
		for _, tr := range batch.TransfersStarted {
			if tr.Kind == engine.TransferLoad && tr.Tier == "cpu" && tr.Request == "b" {
				loaded += tr.Tokens
			}
			if err := e.TransferDone(tr.ID, true, now+1); err != nil {
				t.Fatal(err)
			}
		}
		now += 2
		if batch.Empty() {
			continue
		}
		for _, sc := range batch.Reqs {
			if sc.ID == "b" && sc.Computed < sc.PromptLen {
				if first < 0 {
					first = sc.Computed
				}
				end = sc.Computed + sc.Tokens
			}
		}
		if _, err := e.Complete(batch.ID, engine.Outcome{}, now); err != nil {
			t.Fatal(err)
		}
	}
	return loaded, first, end
}

// Under each restore policy, b reuses a's 96-token prompt from the CPU tier: restore loads it all
// (vLLM's behaviour), recompute loads nothing and prefills the whole prompt on the GPU.
func TestRestorePolicyDecidesTheLoad(t *testing.T) {
	for _, c := range []struct {
		policy string
		loads  bool
	}{{"restore", true}, {"recompute", false}} {
		t.Run(c.policy, func(t *testing.T) {
			e := xferEngine(t, cpuTier+tightGPU)
			if err := e.SetRestorePolicy(c.policy, 1e6, 0, 0); err != nil {
				t.Fatal(err)
			}
			loaded, first, end := reuseFromCPU(t, e)
			if c.loads && (loaded == 0 || first != 96) {
				t.Fatalf("restore: loaded %d, prefill from %d; want a load and prefill from 96", loaded, first)
			}
			if !c.loads && (loaded != 0 || first >= 96 || end != 100) {
				t.Fatalf("recompute: loaded %d, prefill [%d, %d); want none and the CPU-held prefix recomputed", loaded, first, end)
			}
		})
	}
}

// io_aware prices a hit by where it is, as HS's placement does (engine._effective_storage_throughput):
// b keeps 32 tokens on the GPU, and the next 64 are still in this engine's CPU tier, so they are
// priced at the CPU load alone (16 tokens per 10 µs) though the engine has an fs tier, not as an fs
// read plus the load (16 per 14 µs). At a recompute rate of 1.3M tokens/s the balanced load of the
// 68 remaining tokens is then 33, two 16-token chunks; priced as disk-resident it would be 29, one.
func TestIOAwarePricesACPUResidentHitAtTheCPURate(t *testing.T) {
	files := sharedFiles{}
	e := xferEngine(t, fsTier+tightGPU)
	e.ShareTierStorage(files.storage)
	if err := e.SetRestorePolicy("io_aware", 1.3e6, 0, 0); err != nil {
		t.Fatal(err)
	}
	if loaded, first, _ := reuseFromCPU(t, e); loaded != 32 || first != 64 {
		t.Fatalf("loaded %d, prefill from %d; want 32 loaded (priced at the CPU rate) and prefill from 64", loaded, first)
	}
}

func TestSetRestorePolicyRefusals(t *testing.T) {
	if err := xferEngine(t, "").SetRestorePolicy("restore", 1, 0, 0); err == nil {
		t.Error("installed on an engine with no kv_offload")
	}
	if err := mustEngine(t, cpuTier).SetRestorePolicy("restore", 1, 0, 0); err == nil {
		t.Error("installed on an engine whose pricer prices no load")
	}
	if err := xferEngine(t, cpuTier).SetRestorePolicy("lru", 1, 0, 0); err == nil {
		t.Error("an unknown policy was installed")
	}
	if err := xferEngine(t, cpuTier).SetRestorePolicy("io_aware", 1, 2, 0); err == nil {
		t.Error("p95_seconds without request_rate was installed")
	}
}

// Under recompute a prompt on the shared fs tier is not promoted at all: the policy bounds the
// lookup before it starts (as max_load_tokens does), so the reader reads nothing from the disk,
// loads nothing from its CPU tier and prefills the whole prompt. Under restore it is promoted and
// loaded, as vLLM does.
func TestRestorePolicyBoundsTheSecondaryTierLookup(t *testing.T) {
	for _, c := range []struct {
		policy           string
		promoted, loaded int
		first            int
	}{{"restore", 96, 96, 4}, {"recompute", 0, 0, 64}} { // 64: the step budget, the prompt prefilled from 0
		t.Run(c.policy, func(t *testing.T) {
			files := sharedFiles{}
			w := mustEngine(t, fsTier)
			w.ShareTierStorage(files.storage)
			a := req("a", 96, 2)
			if err := w.Add(a, 0); err != nil {
				t.Fatal(err)
			}
			runOne(t, w, 5)
			r := xferEngine(t, fsTier)
			r.ShareTierStorage(files.storage)
			if err := r.SetRestorePolicy(c.policy, 1e6, 0, 0); err != nil {
				t.Fatal(err)
			}
			b := req("b", 0, 2)
			b.Prompt = append(append([]int32(nil), a.Prompt...), 7, 8, 9, 10)
			if err := r.Add(b, 0); err != nil {
				t.Fatal(err)
			}
			started, first := runTiers(t, r, nil)
			var promoted, loaded int
			for _, tr := range started {
				if tr.Kind == engine.TransferLoad && tr.Tier == "1:fs" {
					promoted += tr.Tokens
				}
				if tr.Kind == engine.TransferLoad && tr.Tier == "cpu" {
					loaded += tr.Tokens
				}
			}
			if promoted != c.promoted || loaded != c.loaded || first["b"] != c.first {
				t.Fatalf("promoted %d, loaded %d, first step %d; want %d, %d, %d",
					promoted, loaded, first["b"], c.promoted, c.loaded, c.first)
			}
		})
	}
}

// A restore is priced as HS prices a hit by its placement: a secondary-tier token at the tier's read
// plus the CPU-to-GPU load (1/(b/disk_bw + b/link_bw)), a CPU-tier token at the load alone; with no
// secondary tier, every token at the load alone.
func TestRestoreLoadPriceFollowsPlacement(t *testing.T) {
	fs := xferEngine(t, fsTier)
	for _, c := range []struct {
		name      string
		e         *Engine
		cpu, tier int
		want      float64
	}{
		{"CPU tier only", xferEngine(t, cpuTier), 0, 96, 60e-6}, // 6 blocks at 10 µs
		{"in the CPU tier", fs, 96, 0, 60e-6},
		// fsTier: 6 one-block chunks of 4096 bytes, read at 1 µs/KiB = 24 µs more.
		{"in the fs tier", fs, 0, 96, 84e-6},
		{"half in each", fs, 48, 48, 72e-6},
	} {
		if got := c.e.restoreLoadSeconds(c.cpu, c.tier); math.Abs(got-c.want) > 1e-15 {
			t.Errorf("%s: %v s, want %v", c.name, got, c.want)
		}
	}
}
