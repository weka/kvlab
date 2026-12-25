package benchmark

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFindStraysReportsNodeAndChannel(t *testing.T) {
	const (
		a = "11111111-1111-4111-8111-111111111111"
		c = "33333333-3333-4333-8333-333333333333"
		d = "44444444-4444-4444-8444-444444444444"
	)
	due, ids := []string{a}, []string{a, d, c}
	got := findStrays("think "+c+" ans "+d+" "+d, d, c, due, ids)
	if len(got) != 2 {
		t.Fatalf("got %+v, want 2 strays", got)
	}
	// in prompt order: d before c
	if got[0].UUID != d || got[0].Idx != 1 || got[0].Label != "node-2" || got[0].Where != "content" {
		t.Errorf("got[0]=%+v", got[0])
	}
	if got[1].UUID != c || got[1].Idx != 2 || got[1].Where != "reasoning" {
		t.Errorf("got[1]=%+v", got[1])
	}
	if s := findStrays(c, "", "", due, ids); len(s) != 1 || s[0].Where != "unsplit" {
		t.Errorf("unsplit: %+v", s)
	}
	if s := findStrays(a, a, "", due, ids); len(s) != 0 {
		t.Errorf("an id that was due must not be a stray: %+v", s)
	}
}

func TestMissDumpKeepsOnlyMisses(t *testing.T) {
	dir := t.TempDir()
	d, err := newRequestDumper(dumpMisses, dir, 10)
	if err != nil {
		t.Fatal(err)
	}
	cases := []dumpMeta{
		{Series: 1, Instance: "i", Turn: 0, Expected: []string{"x"}, Found: []bool{true}},
		{Series: 1, Instance: "i", Turn: 1, Expected: []string{"x"}, Found: []bool{false}, MissAbsent: 1},
		{Series: 1, Instance: "i", Turn: 2, Expected: []string{"x"}, Found: []bool{false}, MissSubstituted: 1,
			Strays: []strayMarker{{UUID: "u", Idx: 3, Label: "node-4", Where: "reasoning"}}},
	}
	for _, m := range cases {
		d.dump(m, []byte("req"), []byte("resp"), "merged")
	}
	if got, _ := filepath.Glob(filepath.Join(dir, "*.meta.json")); len(got) != 2 {
		t.Fatalf("miss mode wrote %v, want turns 1 and 2", got)
	}
	d2dir := t.TempDir()
	d2, _ := newRequestDumper(dumpMisses, d2dir, 10)
	d2.onlySubstituted = true
	for _, m := range cases {
		d2.dump(m, []byte("req"), []byte("resp"), "merged")
	}
	got, _ := filepath.Glob(filepath.Join(d2dir, "*.meta.json"))
	if len(got) != 1 || !strings.Contains(got[0], "t002") {
		t.Fatalf("substituted-only wrote %v, want only t002", got)
	}
	b, _ := os.ReadFile(got[0])
	if !strings.Contains(string(b), `"stray_markers"`) || !strings.Contains(string(b), `"reasoning"`) {
		t.Errorf("meta lacks stray details: %s", b)
	}
}
