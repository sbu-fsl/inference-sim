package vllm

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
)

// xferPricer prices steps at 100 µs and a transfer at 10 µs a block.
type xferPricer struct{ FixedPricer }

func (xferPricer) TransferTime(t engine.Transfer) engine.Duration {
	return engine.Duration(10 * t.Blocks)
}
func (xferPricer) TransferBytes(t engine.Transfer) int64 { return 4096 * int64(t.Blocks) }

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
