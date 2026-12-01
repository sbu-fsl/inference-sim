package cmd

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
)

func TestLoadKVRestoreConfig(t *testing.T) {
	write := func(body string) string {
		p := filepath.Join(t.TempDir(), "restore.yaml")
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	r, err := loadKVRestore(write("policy: io_aware\npeak_tflops: 989\nactive_params_b: 8\np95_seconds: 2\nrequest_rate: 1\n"), 2)
	if err != nil {
		t.Fatal(err)
	}
	// HS gpu_compute_band: Y = peak·GPUs·eta / (2·params), eta defaulting to 0.5.
	if want := 989e12 * 2 * 0.5 / (2 * 8e9); math.Abs(r.RecomputeTokensPerSec-want) > 1e-6 {
		t.Errorf("Y = %v tokens/s, want %v", r.RecomputeTokensPerSec, want)
	}
	if r.Policy != "io_aware" || r.P95Seconds != 2 || r.RequestRate != 1 {
		t.Errorf("loaded %+v", r)
	}
	if r, _ := loadKVRestore(write("policy: recompute\npeak_tflops: 100\nactive_params_b: 1\ngpu_eta: 0.25\n"), 1); r.RecomputeTokensPerSec != 100e12*0.25/2e9 {
		t.Errorf("gpu_eta not applied: Y = %v", r.RecomputeTokensPerSec)
	}
	for name, body := range map[string]string{
		"unknown key":      "policy: restore\npeak_tflops: 1\nactive_params_b: 1\nwarp: 9\n",
		"unknown policy":   "policy: lru\npeak_tflops: 1\nactive_params_b: 1\n",
		"no peak":          "policy: restore\nactive_params_b: 1\n",
		"eta above 1":      "policy: restore\npeak_tflops: 1\nactive_params_b: 1\ngpu_eta: 2\n",
		"p95 without rate": "policy: io_aware\npeak_tflops: 1\nactive_params_b: 1\np95_seconds: 2\n",
	} {
		if _, err := loadKVRestore(write(body), 1); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// An engine that takes no restore policy is refused rather than run with the policy ignored (R1);
// no policy is a no-op on any engine.
func TestApplyKVRestoreRefusesAnEngineWithoutIt(t *testing.T) {
	r, err := loadKVRestoreFor(t)
	if err != nil {
		t.Fatal(err)
	}
	if err := applyKVRestore(struct{}{}, &r); err == nil {
		t.Error("a policy was accepted by an engine that takes none")
	}
	if err := applyKVRestore(struct{}{}, nil); err != nil {
		t.Errorf("no policy: %v", err)
	}
}

func loadKVRestoreFor(t *testing.T) (offloading.Restore, error) {
	p := filepath.Join(t.TempDir(), "r.yaml")
	if err := os.WriteFile(p, []byte("policy: recompute\npeak_tflops: 1\nactive_params_b: 1\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	return loadKVRestore(p, 1)
}

// The shipped examples load.
func TestKVRestoreExamples(t *testing.T) {
	for _, p := range []string{"restore", "recompute", "io_aware"} {
		if _, err := loadKVRestore(filepath.Join("..", "examples", "kv-restore", "h100-"+p+".yaml"), 1); err != nil {
			t.Errorf("%s: %v", p, err)
		}
	}
}
