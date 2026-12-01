package vllm

import (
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
			loads, first, end := 0, -1, 0
			for steps := 0; steps < 1000 && e.s.HasRequests(); steps++ {
				batch, err := e.Schedule(now)
				if err != nil {
					t.Fatal(err)
				}
				for _, tr := range batch.TransfersStarted {
					if tr.Kind == engine.TransferLoad && tr.Request == "b" {
						loads++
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
			if c.loads && (loads != 1 || first != 96) {
				t.Fatalf("restore: %d loads, prefill from %d; want one load and prefill from 96", loads, first)
			}
			if !c.loads && (loads != 0 || first >= 96 || end != 100) {
				t.Fatalf("recompute: %d loads, prefill [%d, %d); want none and the CPU-held prefix recomputed", loads, first, end)
			}
		})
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

// With a secondary tier, a restore is priced as HS prices a disk-resident hit: the tier's read plus
// the CPU-to-GPU load (1/(b/disk_bw + b/link_bw)); with the CPU tier alone, the load only.
func TestRestoreLoadPriceIncludesTheSecondaryTierRead(t *testing.T) {
	cpu := xferEngine(t, cpuTier).restoreLoadSeconds(96) // 6 blocks at 10 µs
	if cpu != 60e-6 {
		t.Errorf("CPU tier only: %v s, want 60e-6", cpu)
	}
	// fsTier: 6 one-block chunks of 4096 bytes on the CPU tier, read at 1 µs/KiB = 24 µs more.
	if fs := xferEngine(t, fsTier).restoreLoadSeconds(96); fs != 84e-6 {
		t.Errorf("with an fs tier: %v s, want 84e-6 (60 load + 24 tier read)", fs)
	}
}
