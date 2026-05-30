package main

import (
	"log/slog"

	"agentcache/internal/cache"
	"agentcache/internal/embed"
)

// enforceEmbedderSafety refuses to run the semantic lane LIVE on the lexical bag
// baseline (M14). On the baseline, paraphrases miss and a one-token negation can
// false-hit, so serving live is unsafe. If the active embedder is the bag
// baseline AND semantic's default mode is live, it logs a prominent warning and
// demotes the default to shadow — unless allowBagLive is explicitly set, in which
// case it warns but honours the live default. Returns true if it warned.
//
// Extracted from buildServer so it is unit-testable without booting the server.
func enforceEmbedderSafety(emb embed.Embedder, modes *cache.Modes, allowBagLive bool, log *slog.Logger) bool {
	d, ok := emb.(embed.Described)
	isBag := !ok || d.Kind() == embed.KindBag
	if !isBag {
		return false // a real embedder: nothing to guard
	}
	if modes.Default(cache.PathSemantic) != cache.ModeLive {
		return false // not live by default: the bag baseline only observes
	}
	if allowBagLive {
		log.Warn("semantic lane is LIVE on the lexical bag baseline (allow_bag_live=true): " +
			"paraphrases will miss and lexical negations may false-hit")
		return true
	}
	log.Warn("semantic default is LIVE but the embedder is the lexical bag baseline; " +
		"demoting semantic to shadow (set embedder.allow_bag_live=true to override, or use a real embedder)")
	modes.SetDefault(cache.PathSemantic, cache.ModeShadow)
	return true
}
