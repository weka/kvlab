package benchmark

// Content of a router replay and of the synthetic mode.
//
// Every prompt is a list of node definitions forming one tree,
//
//	node: <id>, parent: <id>
//
// and ends with a query whose answer is fully determined by the prompt:
//
//	paths: <id>, <id>, ...
//
// The answer is one line per queried node, holding the node and its ancestors
// up to the root:
//
//	<id> = <id> > <id> > <id>
//
// That one shape does three jobs:
//
//   - Filler. Node lines fill any input budget, so there is no separate
//     filler text and nothing for a verifying run to add to it.
//   - Output volume. The query names the nodes whose paths together come to the
//     request's max_tokens, just over it, so that a correct answer is as long
//     as the capture's (see graphAnswerIDs).
//   - Verification. The whole answer is known, so whatever part of it the
//     budget allows can be checked. Every id after the first of a line is a
//     lookup of the one before it, at a place in the prompt unrelated to where
//     the last lookup went, and each line starts afresh, so a wrong lookup
//     spoils the rest of its line and no more.
//
// The score is a measurement, not a pass mark: how well a model follows such
// paths depends on the model and falls with context length. It is comparable
// between runs of one model, and corruption shows as a drop.
//
// A turn continues the previous one from its very end. The query stays in the
// history, its answer follows as the assistant message, and the new nodes come
// after that, so a request is its predecessor's prompt plus output plus new
// input. A reply that differs from the correct answer is scored as given and
// replaced by the correct one in the history (see graphPrompt.answered). Prompts are built the same with and without --verify,
// which decides whether answers are scored and whether ignore_eos is sent (see
// forceVolume); nothing else in a request differs.
//
// Determinism and sharing. Node ids and parents derive from a hash chain over
// the content stamp and the captured hashes of everything before them. Two
// requests agree on content exactly as far as their captured prompts agree,
// which is all a prefix cache can share, and one seed reproduces it. A parent
// can therefore be any earlier node, in any earlier block, except that tools and
// system prompt do not refer to each other. The answers in the history are
// derived the same way. Only what a model says besides its answer is not: its
// reasoning, and the text ignore_eos forces after it.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/weka/kvlab/llm"
)

// graphInstruction leads every graph prompt.
const graphInstruction = "The messages define a tree, one node per line, as 'node: ID, parent: ID'. " +
	"A query is 'paths: ID, ID, ...'. For every ID in the query, in order, write one line: that ID, then ' = ', " +
	"then all its ancestors separated by ' > ', starting at its parent and ending at the root. " +
	"Output nothing else, and never call a tool. Never stop early, skip or abbreviate."

// graphLineBytes is the size of one node line, newline included.
const graphLineBytes = len("node: , parent: \n") + 2*36

// graphIDBytes is an id's share of an answer: the id and a separator.
const graphIDBytes = 36 + len(" > ")

// graphIDTokens is an id's output tokens, separator included, where the server
// was not asked (measureIDTokens): a dry run.
const graphIDTokens = 25

// graphKey identifies a position in a captured conversation: a hash over the
// stamp and every captured block up to it.
type graphKey [32]byte

func (k graphKey) next(parts ...string) graphKey {
	h := sha256.New()
	h.Write(k[:])
	for _, p := range parts {
		var n [8]byte
		binary.BigEndian.PutUint64(n[:], uint64(len(p)))
		h.Write(n[:])
		h.Write([]byte(p))
	}
	var out graphKey
	h.Sum(out[:0])
	return out
}

// graphRootKey is where all content under a stamp starts; its one node is the
// root of the tree.
func graphRootKey(stamp string) graphKey { return graphKey{}.next("graph", stamp) }

// draw is a pseudo-random number fixed by the position, label and index.
func (k graphKey) draw(label string, i int) uint64 {
	d := k.next(label, fmt.Sprint(i))
	return binary.BigEndian.Uint64(d[:8])
}

// block is the tag of the c-th run of graphBlockNodes nodes defined at k.
func (k graphKey) block(c int) uint64 {
	if c == 0 {
		return binary.BigEndian.Uint64(k[:8]) >> (64 - graphBlockBits)
	}
	return k.draw("block", c) >> (64 - graphBlockBits)
}

// A node id says which block of which conversation it is from. Its first half
// is the block's tag and the node's place in the block, scrambled so that ids
// look unrelated to a model; its second half is a digest of the first. So an id
// is recognisable as kvlab's with no record of the ids in use, which tells a
// leak from an invented id, and its owner is found by looking up one tag.
//
// The tag names a block, not a session: sessions whose captures agree on a
// block must send the same ids for it, or they would share no cached prefix.
const (
	graphIDBits     = 60 // a UUID's first half less its version
	graphIndexBits  = 14
	graphBlockBits  = graphIDBits - graphIndexBits
	graphBlockNodes = 1 << graphIndexBits
	graphIDMask     = 1<<graphIDBits - 1
)

type nodeID uint64

// The scramble is two rounds of multiply and xor-shift, each of them
// invertible in graphIDBits bits; the inverses are applied in reverse order.
const (
	scrambleMul1, unscrambleMul1 = 0xbf58476d1ce4e5b9, 0x96de1b173f119089
	scrambleMul2, unscrambleMul2 = 0x94d049bb133111eb, 0x319642b2d24d8ec3
)

func newNodeID(block uint64, i int) nodeID {
	x := block<<graphIndexBits | uint64(i)
	x ^= x >> 30
	x = x * scrambleMul1 & graphIDMask
	x ^= x >> 27
	x = x * scrambleMul2 & graphIDMask
	x ^= x >> 31
	return nodeID(x)
}

func (id nodeID) origin() (block uint64, i int) {
	x := uint64(id)
	x ^= x >> 31
	x = x * unscrambleMul2 & graphIDMask
	x ^= x>>27 ^ x>>54
	x = x * unscrambleMul1 & graphIDMask
	x ^= x >> 30
	return x >> graphIndexBits, int(x & (graphBlockNodes - 1))
}

// mix64 is a cheap hash (splitmix64) for numbers derived from an id.
func mix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ x>>30) * 0xbf58476d1ce4e5b9
	x = (x ^ x>>27) * 0x94d049bb133111eb
	return x ^ x>>31
}

// appendTo writes the id as a version 4 UUID.
func (id nodeID) appendTo(b []byte) []byte {
	var raw [16]byte
	binary.BigEndian.PutUint64(raw[:8], uint64(id)>>12<<16|4<<12|uint64(id)&0xfff)
	binary.BigEndian.PutUint64(raw[8:], mix64(uint64(id))&(1<<62-1)|1<<63)
	return appendUUID(b, raw)
}

func (id nodeID) String() string { return string(id.appendTo(make([]byte, 0, 36))) }

// parseNodeID reads an id back; ok is false for any other UUID.
func parseNodeID(u string) (id nodeID, ok bool) {
	if len(u) != 36 {
		return 0, false
	}
	hi, err := strconv.ParseUint(u[:8]+u[9:13]+u[14:18], 16, 64)
	if err != nil {
		return 0, false
	}
	id = nodeID(hi>>16<<12 | hi&0xfff)
	return id, strings.EqualFold(id.String(), u)
}

// graphTurn is one answered query, kept to be sent back as history.
type graphTurn struct {
	query        string
	content      string
	reasoning    string
	reasoningKey string
	overrun      int // see graphPrompt.overrun
}

// graphSession is the live side of one replayed session: the answered query at
// each position of the captured conversation. It is keyed by
// position rather than by "the previous request" because captured requests
// fork: a side question and the user's real next turn both continue the same
// earlier answer, and each must find it.
type graphSession struct {
	mu    sync.Mutex
	turns map[graphKey]graphTurn
	// claimed is the blocks this session has sent, and holder its place in
	// graphOwners. All are used under --verify only.
	claimed map[uint64]bool
	holder  int
	self    uuidHolder
}

func newGraphSession() *graphSession {
	return &graphSession{turns: map[graphKey]graphTurn{}, claimed: map[uint64]bool{}}
}

// graphBlock is a run of nodes defined together, numbered from 0.
type graphBlock struct {
	tag   uint64
	nodes int
}

// graphOwners says which sessions of the run sent a block, for naming the
// owner of a leaked id. It keeps finished sessions: their KV outlives them.
// It holds one entry per block sent, about 40 bytes, and no ids.
type graphOwners struct {
	mu      sync.Mutex
	holders []graphHolder
	blocks  map[uint64]blockOwner
	// synthetic says the sessions were generated, from seed: a contamination
	// report then has no file indices to give.
	synthetic bool
	seed      int64
}

// uuidHolder is what a contamination report says about a session: enough to
// replay it (--replay-series-indices takes the file index).
type uuidHolder struct {
	Series    int
	SessionID string
	FileIdx   int
	Pass      int
}

type graphHolder struct {
	uuidHolder
	finished bool
}

// blockOwner is the first session to send a block and how many have.
type blockOwner struct{ first, sessions int32 }

func newGraphOwners() *graphOwners {
	return &graphOwners{blocks: map[uint64]blockOwner{}}
}

func (o *graphOwners) add(g *graphSession, h uuidHolder) {
	o.mu.Lock()
	defer o.mu.Unlock()
	g.holder, g.self = len(o.holders), h
	o.holders = append(o.holders, graphHolder{uuidHolder: h})
}

func (o *graphOwners) finish(g *graphSession) {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.holders[g.holder].finished = true
}

// claim records that g is sending blocks. A request mostly repeats blocks g
// sent before, so the run-wide lock is taken for the new ones alone.
func (o *graphOwners) claim(g *graphSession, blocks []graphBlock) {
	if o == nil {
		return
	}
	var fresh []uint64
	g.mu.Lock()
	for _, b := range blocks {
		if !g.claimed[b.tag] {
			g.claimed[b.tag] = true
			fresh = append(fresh, b.tag)
		}
	}
	g.mu.Unlock()
	if len(fresh) == 0 {
		return
	}
	o.mu.Lock()
	defer o.mu.Unlock()
	for _, tag := range fresh {
		e, sent := o.blocks[tag]
		if !sent {
			e.first = int32(g.holder)
		}
		e.sessions++
		o.blocks[tag] = e
	}
}

// graphOrigin is where a leaked id came from.
type graphOrigin struct {
	Same bool // the session that received it sent it, in another prompt
	// First is the first session that sent the id's block and Sessions how
	// many have; 0 means none of this run, so another kvlab run did.
	First    graphHolder
	Sessions int
}

func (o *graphOwners) origin(id string, self *graphSession) (from graphOrigin) {
	node, ok := parseNodeID(id)
	if o == nil || !ok {
		return from
	}
	tag, _ := node.origin()
	self.mu.Lock()
	from.Same = self.claimed[tag]
	self.mu.Unlock()
	o.mu.Lock()
	defer o.mu.Unlock()
	if e, sent := o.blocks[tag]; sent {
		from.First, from.Sessions = o.holders[e.first], int(e.sessions)
	}
	return from
}

func (from graphOrigin) String() string {
	first := fmt.Sprintf("series=%d session=%s file-index=%d pass=%d",
		from.First.Series, from.First.SessionID, from.First.FileIdx, from.First.Pass)
	if from.First.finished {
		first += " (finished)"
	}
	switch {
	case from.Same && from.Sessions > 1:
		return fmt.Sprintf("this same session, in a prompt of another agent or branch; also sent by %d other session(s)", from.Sessions-1)
	case from.Same:
		return "this same session, in a prompt of another agent or branch"
	case from.Sessions > 1:
		return fmt.Sprintf("%s, and %d more session(s) that share this content", first, from.Sessions-1)
	case from.Sessions == 1:
		return first
	}
	return "no session of this run: another kvlab run on this fleet"
}

func (g *graphSession) turn(k graphKey) (graphTurn, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	t, ok := g.turns[k]
	return t, ok
}

func (g *graphSession) record(k graphKey, t graphTurn) {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.turns[k] = t
}

// graphText is one system block or message of a graph prompt.
type graphText struct {
	role         string
	text         string
	tree         bool // text is treeText
	cacheControl string
	reasoning    string
	reasoningKey string
}

func (t graphText) json() interface{} {
	if t.tree {
		return treeText(t.text)
	}
	return t.text
}

// graphPrompt is a request's content before it takes a wire format.
type graphPrompt struct {
	system []graphText
	tools  []string // descriptions, parallel to the captured tool count
	msgs   []graphText

	key        graphKey // position the answer is recorded under
	query      string
	answer     []graphPath // the correct output
	answerText string
	overrun    int          // answer bytes past the output budget
	blocks     []graphBlock // the nodes defined in the prompt
	history    []string     // live model output the prompt carries
}

// graphWalk accumulates the tree while a request is walked front to back.
type graphWalk struct {
	key     graphKey
	nodes   []nodeID
	parents []int // -1 for the root
	depths  []int // nodes on the path to the root, both ends included
	blocks  []graphBlock
	// section is the first node of the section being defined: a new node's
	// parent is the root or a node from here on.
	section int
	// credit is content bytes owed (positive) or overspent (negative), from
	// rounding to whole lines and from queries, which the capture has no
	// counterpart for. Later blocks absorb it.
	credit int
}

// define adds the n nodes of the block at the current position and returns
// their lines.
func (w *graphWalk) define(n int) string {
	var b strings.Builder
	b.Grow(n * graphLineBytes)
	line := make([]byte, 0, graphLineBytes+1)
	w.nodes, w.parents, w.depths = slices.Grow(w.nodes, n), slices.Grow(w.parents, n), slices.Grow(w.depths, n)
	var tag uint64
	for i := range n {
		if i%graphBlockNodes == 0 {
			tag = w.key.block(i / graphBlockNodes)
			w.blocks = append(w.blocks, graphBlock{tag, min(n-i, graphBlockNodes)})
		}
		id, parent, depth := newNodeID(tag, i%graphBlockNodes), -1, 1
		line = line[:0]
		if i > 0 {
			line = append(line, '\n')
		}
		line = id.appendTo(append(line, "node: "...))
		if have := len(w.nodes); have == 0 {
			line = append(line, ", root"...)
		} else {
			// mix64 of the id itself is its second half, in plain sight.
			if parent = int(mix64(^uint64(id)) % uint64(1+have-w.section)); parent > 0 {
				parent += w.section - 1
			}
			depth += w.depths[parent]
			line = w.nodes[parent].appendTo(append(line, ", parent: "...))
		}
		w.nodes, w.parents, w.depths = append(w.nodes, id), append(w.parents, parent), append(w.depths, depth)
		b.Write(line)
	}
	return b.String()
}

// fill defines nodes worth budget bytes, at least one so that no block is
// empty, and returns their lines.
func (w *graphWalk) fill(budget int, label ...string) string {
	w.key = w.key.next(label...)
	w.credit += budget
	n := max(1, w.credit/graphLineBytes)
	w.credit -= n * graphLineBytes
	return w.define(n)
}

// ask builds the query for the current position and its answer, which holds
// ids ids if the tree allows it.
//
// The first path starts at one of the newest nodes, so every request reads what
// it just added; the rest start anywhere in the prompt.
func (w *graphWalk) ask(ids int) (query string, answer []graphPath) {
	n, left := len(w.nodes), max(ids, graphMinPath)
	asked := map[int]bool{}
	var targets []string
	// take asks for the first node, going back from start, whose path fits.
	take := func(start int, fits func(path int) bool) bool {
		for back := range n {
			i := (start - back + n) % n
			if asked[i] || !fits(w.depths[i]) {
				continue
			}
			asked[i] = true
			left -= w.depths[i]
			p := graphPath{w.nodes[i].String()}
			for a := w.parents[i]; a >= 0; a = w.parents[a] {
				p = append(p, w.nodes[a].String())
			}
			targets, answer = append(targets, p[0]), append(answer, p)
			return true
		}
		return false
	}
	fills := func(path int) bool { return path == left }
	// fits leaves nothing, or enough for another path.
	fits := func(path int) bool {
		return path >= graphMinPath && (path == left || path+graphMinPath <= left)
	}
	some := func(path int) bool { return path >= graphMinPath && path <= left }
	if newest := n - 1 - int(w.key.draw("newest", 0)%uint64(min(3, n))); !take(newest, fits) && !take(newest, some) {
		// The tree is its root alone, or the budget is under one path.
		take(newest, func(int) bool { return true })
	}
	for try := 0; left >= graphMinPath; try++ {
		start := int(w.key.draw("any", try) % uint64(n))
		if left <= graphFillPath && take(start, fills) {
			break
		}
		if !take(start, fits) && !take(start, some) {
			break
		}
	}
	return "paths: " + strings.Join(targets, ", "), answer
}

// graphMinPath is the shortest path worth asking for, a node and the root.
// graphFillPath is how much of an answer is left when one path is sought to
// fill it exactly; paths of up to that length are common in any large tree.
// graphExampleIDs is the size of the answer that opens a conversation: about
// two paths.
const (
	graphMinPath    = 2
	graphFillPath   = 12
	graphExampleIDs = 8
)

// graphAnswerIDs is how many ids an answer must hold to use up maxTokens.
//
// A correct reply then runs to its budget, so output volume matches the
// capture's and whatever is short of it is the model's doing: it stopped early
// or answered something else. The part past the budget is never generated; the
// history carries it (see graphPrompt.answered). An id's token count varies
// from id to id, so an answer's varies with the square root of its ids, and the
// margin is in proportion to that root. At this width about one reply in a
// hundred still ends short of its budget, by a few tokens.
func graphAnswerIDs(maxTokens int, idTokens float64) int {
	if idTokens <= 0 {
		idTokens = graphIDTokens
	}
	const margin = 6
	// Solves ids*idTokens - margin*sqrt(ids) = maxTokens.
	root := (margin + math.Sqrt(margin*margin+4*idTokens*float64(max(maxTokens, 0)))) / (2 * idTokens)
	return int(math.Ceil(root * root))
}

// graphPath is one line of an answer: a node, then its ancestors to the root.
type graphPath []string

func (p graphPath) String() string { return p[0] + " = " + strings.Join(p[1:], " > ") }

func answerText(answer []graphPath) string {
	lines := make([]string, len(answer))
	for i, p := range answer {
		lines[i] = p.String()
	}
	return strings.Join(lines, "\n")
}

// messageBudget is the text size a captured message is worth: its captured
// size less thinking signatures, which a server does not tokenize.
func messageBudget(m RouterReplayMessage, sz replaySizing) int {
	src := m.contentSource()
	total := sz.budget(src.Bytes, src.Tokens)
	weights := make([]int, len(m.BlockTypes))
	for i, t := range m.BlockTypes {
		weights[i] = blockWeight(t)
	}
	for i, share := range weightedShares(total, weights) {
		if m.BlockTypes[i] == "thinking" {
			total -= share - share*thinkingTextPermille/1000
		}
	}
	return sz.scaled(max(total, 0))
}

// prompt builds req's content. stamp separates this run's content from every
// other's, and maxTokens is the output budget the query has to fill.
func (g *graphSession) prompt(req RouterReplayRequest, stamp string, sz replaySizing, maxTokens int) *graphPrompt {
	p := &graphPrompt{}
	root := graphRootKey(stamp)
	w := &graphWalk{key: root}

	lead := graphInstruction + "\n" + w.define(1)
	w.section = 1
	if stamp != "" {
		lead = fmt.Sprintf("<ignore>RUN_GUID: %s</ignore>\n", stamp) + lead
	}
	p.system = append(p.system, graphText{role: "system", text: lead})
	for _, b := range effectiveSystemBlocks(req.SystemBlocks) {
		p.system = append(p.system, graphText{role: "system", tree: true, cacheControl: b.CacheControl,
			text: w.fill(sz.systemBytes(b), "system", b.Hash)})
	}
	hoisted, conv := splitHoistedSystem(req)
	for _, m := range hoisted {
		p.system = append(p.system, graphText{role: "system", tree: true, text: w.fill(messageBudget(m, sz), "system", m.contentSeed())})
	}
	// Templates differ on whether tools or the system prompt come first, and
	// sessions often share one but not the other. So neither depends on the
	// other: not in ids, parents, or size. The messages depend on both.
	system, systemCredit := w.key, w.credit
	w.key, w.credit, w.section = root, 0, len(w.nodes)
	if req.Tools != nil && req.Tools.Count > 0 {
		for i, share := range toolShares(req.Tools, sz) {
			p.tools = append(p.tools, w.fill(share, "tool", req.Tools.Hash, fmt.Sprint(i)))
		}
	}
	w.key, w.credit, w.section = system.next("tools", string(w.key[:])), w.credit+systemCredit, 1
	if sz.ModelFactor != 0 {
		// Two instances of a session can hold the same captured messages at
		// different sizes. An answer of one is no answer in the other.
		w.key = w.key.next("model factor", fmt.Sprint(sz.ModelFactor))
	}
	example := len(w.nodes) > 1

	addQuery := func(q string) {
		w.credit -= len(q) + 2
		if n := len(p.msgs); n > 0 && p.msgs[n-1].role == "user" {
			p.msgs[n-1].text += "\n\n" + q
			return
		}
		p.msgs = append(p.msgs, graphText{role: "user", tree: true, text: q})
	}
	// One answered query opens the conversation. A model that has seen an answer
	// gives the next one the same way, so the first request of a session, which
	// has no answer in its history yet, is no worse off than the rest.
	if example {
		query, answer := w.ask(graphExampleIDs)
		addQuery(query)
		text := answerText(answer)
		w.credit -= len(text)
		p.msgs = append(p.msgs, graphText{role: "assistant", text: text})
	}
	for _, m := range conv {
		if m.Role != "assistant" {
			role := roleOrUser(m.Role)
			if isSystemRole(m.Role) {
				role = "system"
			}
			p.msgs = append(p.msgs, graphText{role: role, tree: true, cacheControl: m.CacheControl,
				text: w.fill(messageBudget(m, sz), role, m.contentSeed())})
			continue
		}
		t, live := g.turn(w.key)
		if live {
			w.credit -= t.overrun
			p.history = append(p.history, t.content, t.reasoning)
		} else {
			// Nothing was generated here in this run: the capture opens with
			// history, or the request failed. The correct answer stands in, at
			// about the captured message's size; new nodes make up the rest.
			size := messageBudget(m, sz)
			query, answer := w.ask(size / graphIDBytes)
			t.query, t.content = query, answerText(answer)
			w.credit += size - len(t.content)
		}
		addQuery(t.query)
		p.msgs = append(p.msgs, graphText{role: "assistant", text: t.content, cacheControl: m.CacheControl,
			reasoning: t.reasoning, reasoningKey: t.reasoningKey})
		w.key = w.key.next("assistant", m.contentSeed())
	}
	p.key = w.key
	idTokens := sz.IDTokens
	if idTokens <= 0 {
		idTokens = graphIDTokens
	}
	p.query, p.answer = w.ask(graphAnswerIDs(maxTokens, idTokens))
	p.answerText = answerText(p.answer)
	p.overrun = max(0, len(p.answerText)-int(float64(maxTokens)/idTokens*float64(graphIDBytes)))
	addQuery(p.query)
	if req.cacheTail {
		p.msgs[len(p.msgs)-1].cacheControl = "ephemeral"
	}
	p.blocks = w.blocks
	return p
}

// textBytes is the size of the prompt's text.
func (p *graphPrompt) textBytes() int {
	n := 0
	for _, t := range [][]graphText{p.system, p.msgs} {
		for _, m := range t {
			n += len(m.text)
		}
	}
	for _, d := range p.tools {
		n += len(d)
	}
	return n
}

// canonical is the prompt's text in order, for the cache estimator.
func (p *graphPrompt) canonical() string {
	var b strings.Builder
	b.Grow(p.textBytes())
	for _, s := range p.system {
		b.WriteString(s.text)
	}
	for _, d := range p.tools {
		b.WriteString(d)
	}
	for _, m := range p.msgs {
		b.WriteString(m.text)
	}
	return b.String()
}

// releaseText drops the text once the request body holds it. The prompt itself
// is kept until the response is scored, and with many requests in flight a
// second copy of every one is most of the memory a run takes.
func (p *graphPrompt) releaseText() { p.system, p.tools, p.msgs = nil, nil, nil }

// ids lists every node defined in the prompt, in order.
func (p *graphPrompt) ids() []string {
	var out []string
	for _, b := range p.blocks {
		for i := range b.nodes {
			out = append(out, newNodeID(b.tag, i).String())
		}
	}
	return out
}

func (p *graphPrompt) defines(id nodeID) bool {
	tag, i := id.origin()
	return slices.ContainsFunc(p.blocks, func(b graphBlock) bool { return b.tag == tag && i < b.nodes })
}

// graphScore is a response held against the correct answer.
type graphScore struct {
	Expected []string // the ancestors due
	Found    []bool   // for each, whether the response has it where it is due
	Missing  int      // of those not found, how many the response has nothing for
	Lines    int      // lines the response has
	Invalid  int      // of those, lines that are not a correct line of the answer
}

// wrong is how many ids the response has another id in place of.
func (s graphScore) wrong() int {
	n := -s.Missing
	for _, ok := range s.Found {
		if !ok {
			n++
		}
	}
	return n
}

// exact: everything due is there and nothing else is.
func (s graphScore) exact() bool { return s.Invalid == 0 && !slices.Contains(s.Found, false) }

func (p *graphPrompt) score(resp string, cut bool) graphScore {
	return scoreGraphAnswer(p.answerText, resp, cut)
}

// scoreGraphAnswer compares a response with the correct answer line by line.
//
// A line belongs to the queried node it opens with, wherever it stands, and is
// valid if the right ancestors follow in the right order. Any other line is
// invalid, whatever it says. The separators are not compared: a model that
// slips on one repeats it from its own history, and it says nothing about the
// ids.
//
// cut says the response used up its output budget. It then owes the answer only
// as far as its own length would have reached, so what other text used up is
// missing and what the budget had no room for is not; a last line that ends
// early is no error; and text after the last queried node is not looked at,
// since ignore_eos forces it. A response that ended by itself owes everything.
func scoreGraphAnswer(answer, resp string, cut bool) graphScore {
	resp = strings.TrimSpace(resp)
	if cut && strings.HasPrefix(resp, answer) {
		resp = answer
	}
	paths := strings.Split(answer, "\n")
	at := make(map[string]int, len(paths))
	want, got := make([][]string, len(paths)), make([][]string, len(paths))
	for i, p := range paths {
		want[i] = strings.FieldsFunc(p, graphSeparator)
		at[want[i][0]] = i
	}
	var s graphScore
	spent, left := 0, len(paths) // spent: response bytes, valid lines as the answer has them
	lines := strings.Split(resp, "\n")
	for n, line := range lines {
		if cut && left == 0 {
			break
		}
		ids := strings.FieldsFunc(line, graphSeparator)
		if len(ids) == 0 {
			continue
		}
		s.Lines++
		ends := cut && n == len(lines)-1
		i, asked := at[ids[0]]
		if !asked || got[i] != nil {
			spent += len(line) + 1
			inFirstID := func(path string) bool { return strings.HasPrefix(path, line) }
			if !ends || !slices.ContainsFunc(paths, inFirstID) {
				s.Invalid++
			}
			continue
		}
		left--
		if last := len(ids) - 1; ends && last > 0 && last < len(want[i]) && len(ids[last]) < len(want[i][last]) && strings.HasPrefix(want[i][last], ids[last]) {
			spent += len(ids[last])
			ids = ids[:last]
		}
		got[i] = ids
		if len(ids) > len(want[i]) || !slices.Equal(ids, want[i][:len(ids)]) || len(ids) < len(want[i]) && !ends {
			s.Invalid++
			spent += len(line) + 1
			continue
		}
		spent += len(graphPath(ids).String())
		if !ends {
			spent++
		}
	}
	end := 0
	for i, path := range want {
		end += len(path[0]) + len(" = ")
		for k := 1; k < len(path); k++ {
			end += len(path[k])
			given := k < len(got[i])
			if given || !cut || end <= spent {
				s.Expected = append(s.Expected, path[k])
				s.Found = append(s.Found, given && got[i][k] == path[k])
				if !given {
					s.Missing++
				}
			}
			end += len(" > ")
		}
		end += len("\n") - len(" > ")
	}
	return s
}

// graphContextBounds are the upper prompt-token bounds of the context lengths
// correctness is reported by; the last range is open.
var graphContextBounds = [...]int{50_000, 100_000, 200_000, 300_000}

// graphByContext counts correctness by prompt length: how a model holds up as
// context grows is what a run's one overall ratio hides.
type graphByContext struct {
	mu   sync.Mutex
	rows [len(graphContextBounds) + 1]graphContextRow
}

type graphContextRow struct {
	Requests, Exact, Due, Correct, Missing, Lines, Invalid int64
}

func (g *graphByContext) observe(m *RequestMetrics) {
	if len(m.ExpectedUUIDs) == 0 {
		return
	}
	i := 0
	for prompt := m.UsageData.InputTokens.Count + m.UsageData.CachedTokens.Count; i < len(graphContextBounds) && prompt > graphContextBounds[i]; i++ {
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	r := &g.rows[i]
	r.Requests++
	if m.ExactMatch {
		r.Exact++
	}
	r.Due += int64(len(m.UUIDFound))
	for _, ok := range m.UUIDFound {
		if ok {
			r.Correct++
		}
	}
	r.Missing += int64(m.MissAbsent)
	r.Lines += int64(m.AnswerLines)
	r.Invalid += int64(m.InvalidLines)
}

// lines renders the graph score for the summary: totals, then the context
// ranges that saw a request. Missing and wrong ids stand apart because they say
// different things: missing ones follow from a model that did not answer as
// asked, wrong ones from a lookup that went astray, which is what corrupted KV
// looks like.
func (g *graphByContext) lines() []string {
	g.mu.Lock()
	defer g.mu.Unlock()
	var t graphContextRow
	for _, r := range g.rows {
		t.Requests += r.Requests
		t.Exact += r.Exact
		t.Due += r.Due
		t.Correct += r.Correct
		t.Missing += r.Missing
		t.Lines += r.Lines
		t.Invalid += r.Invalid
	}
	line := func(label string, n, of int64) string {
		return fmt.Sprintf("%-37s: %d/%d (%s)", label, n, of, pctOf(n, of))
	}
	out := []string{
		line("IDs correct", t.Correct, t.Due),
		line("  wrong", t.Due-t.Correct-t.Missing, t.Due),
		line("  missing", t.Missing, t.Due),
		line("Invalid lines", t.Invalid, t.Lines),
		line("Answers correct", t.Exact, t.Requests),
	}
	for i, r := range g.rows {
		if r.Requests == 0 {
			continue
		}
		label := fmt.Sprintf("over %dk", graphContextBounds[len(graphContextBounds)-1]/1000)
		if i < len(graphContextBounds) {
			label = fmt.Sprintf("up to %dk", graphContextBounds[i]/1000)
		}
		out = append(out, line("  IDs, context "+label, r.Correct, r.Due))
	}
	return out
}

func graphSeparator(r rune) bool { return r == ' ' || r == '=' || r == '>' || r == ',' }

// answerChannel is the text a graph answer is read from: the content, or the
// reasoning when the budget ended before any content.
func answerChannel(m *RequestMetrics) string {
	if strings.TrimSpace(m.ContentOnly) != "" {
		return m.ContentOnly
	}
	return m.ReasoningOnly
}

// answered is this prompt's turn as history: its query and the correct answer,
// which a correct reply is, as far as its budget (cut) let it get. wrong says
// that the reply is anything else.
//
// A model imitates the replies it finds in its history, so a mistake left
// there makes further ones likely, and later scores would measure that instead
// of the server. The price is that the next request leaves the server's cached
// state at the first difference and has the rest of the answer computed. A
// reply cut off by its budget is completed, which leaves the cached state
// whole, and shows the model no answer that stops halfway.
//
// forced says ignore_eos was set: text after the whole answer is then not the
// model's mistake, and stays so that the next request continues it.
func (p *graphPrompt) answered(m *RequestMetrics, cut, forced bool) (t graphTurn, wrong bool) {
	t = graphTurn{query: p.query, content: p.answerText, overrun: p.overrun}
	reply := strings.TrimSpace(answerChannel(m))
	whole := reply == p.answerText || forced && strings.HasPrefix(reply, p.answerText)
	if !whole && !(cut && strings.HasPrefix(p.answerText, reply)) {
		return t, true
	}
	if whole {
		t.content = m.ContentOnly
	}
	if whole || m.ContentOnly != "" {
		t.reasoning, t.reasoningKey = m.ReasoningOnly, m.ReasoningKey
	}
	return t, false
}

// graphLeaks lists the node ids in resp that some kvlab prompt defined and
// this one did not. Ids in the live output the prompt carries count as its
// own, so one leak is reported when it happens and not on every later turn
// that repeats it.
//
// It runs on every verified response, so the history, which is long, is
// searched only for the ids nothing else accounts for.
func (p *graphPrompt) graphLeaks(resp string) []string {
	var out []string
	for _, u := range uuidRe.FindAllString(resp, -1) {
		if id, ok := parseNodeID(u); !ok || p.defines(id) || slices.Contains(out, u) {
			continue
		}
		if !slices.ContainsFunc(p.history, func(h string) bool { return strings.Contains(h, u) }) {
			out = append(out, u)
		}
	}
	return out
}

// buildGraphBody renders p in the target's wire format. The tools array keeps
// its captured count and size, and tool_choice is "auto": under "none" a server
// may leave the tools out of the prompt, and with them the prompt's captured
// size and the part of the tree they define. The prompt asks for text, so a
// model that calls a tool instead has given no answer and is scored that way.
func buildGraphBody(p *graphPrompt, req RouterReplayRequest, apiType, model, stamp string, maxTokens int, forceVolume bool, reasoningEffort, thinking string) ([]byte, error) {
	body := map[string]interface{}{"model": model, "max_tokens": maxTokens, "stream": req.Stream}
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}
	if req.TopP != nil {
		body["top_p"] = *req.TopP
	}
	if apiType == "anthropic" {
		graphAnthropicBody(body, p, req, stamp)
	} else {
		graphOpenAIBody(body, p, req, stamp, reasoningEffort, thinking, apiType == "openai_sglang")
		if forceVolume { // no Anthropic equivalent
			body["ignore_eos"] = true
		}
	}
	return appendJSON(make([]byte, 0, p.textBytes()*21/20+4096), body)
}

// treeText is text made of node lines and queries: nothing in it needs
// escaping in JSON but the newlines.
type treeText string

// appendJSON is json.Marshal for a request body, with the same output. A body
// is nearly all treeText, which is copied a line at a time where encoding/json
// would test every byte of it and then copy it twice.
func appendJSON(b []byte, v interface{}) ([]byte, error) {
	var err error
	switch v := v.(type) {
	case treeText:
		b = append(b, '"')
		for rest, more := string(v), true; more; {
			var line string
			line, rest, more = strings.Cut(rest, "\n")
			b = append(b, line...)
			if more {
				b = append(b, `\n`...)
			}
		}
		return append(b, '"'), nil
	case string:
		// Keys, roles and the like; anything needing an escape is for Marshal.
		if !strings.ContainsFunc(v, func(r rune) bool { return r < ' ' || r > '~' || strings.ContainsRune(`"\<>&`, r) }) {
			return append(append(append(b, '"'), v...), '"'), nil
		}
	case map[string]interface{}:
		b = append(b, '{')
		for i, k := range slices.Sorted(maps.Keys(v)) {
			if i > 0 {
				b = append(b, ',')
			}
			if b, err = appendJSON(b, k); err != nil {
				return nil, err
			}
			if b, err = appendJSON(append(b, ':'), v[k]); err != nil {
				return nil, err
			}
		}
		return append(b, '}'), nil
	case []map[string]interface{}:
		b = append(b, '[')
		for i, e := range v {
			if i > 0 {
				b = append(b, ',')
			}
			if b, err = appendJSON(b, e); err != nil {
				return nil, err
			}
		}
		return append(b, ']'), nil
	}
	enc, err := json.Marshal(v)
	return append(b, enc...), err
}

func graphAnthropicBody(body map[string]interface{}, p *graphPrompt, req RouterReplayRequest, stamp string) {
	if req.TopK != nil {
		body["top_k"] = *req.TopK
	}
	if len(req.Thinking) > 0 {
		body["thinking"] = json.RawMessage(req.Thinking)
	}
	block := func(t graphText) map[string]interface{} {
		b := map[string]interface{}{"type": "text", "text": t.json()}
		if t.cacheControl != "" {
			b["cache_control"] = map[string]string{"type": t.cacheControl}
		}
		return b
	}
	var system, msgs []map[string]interface{}
	for _, s := range p.system {
		system = append(system, block(s))
	}
	for _, m := range p.msgs {
		// Thinking is left out: it is only accepted back with the signature
		// it came with, and earlier turns' thinking is not part of the prompt.
		msgs = append(msgs, map[string]interface{}{"role": m.role, "content": []map[string]interface{}{block(m)}})
	}
	body["system"], body["messages"] = system, msgs
	if len(p.tools) > 0 {
		tools := make([]map[string]interface{}, len(p.tools))
		for i, d := range p.tools {
			tools[i] = toolSkeleton(req.Tools, i)
			tools[i]["description"] = treeText(d)
		}
		body["tools"] = prependRunStampTool(tools, stamp)
		body["tool_choice"] = map[string]string{"type": "auto"}
	}
}

func graphOpenAIBody(body map[string]interface{}, p *graphPrompt, req RouterReplayRequest, stamp, reasoningEffort, thinking string, sglang bool) {
	setOpenAIReplayOptions(body, req.Stream, reasoningEffort, thinking, sglang)
	var msgs []map[string]interface{}
	for _, m := range append(append([]graphText(nil), p.system...), p.msgs...) {
		msg := map[string]interface{}{"role": m.role, "content": m.json()}
		if m.reasoning != "" {
			msg[m.reasoningKey] = m.reasoning
		}
		msgs = append(msgs, msg)
	}
	body["messages"] = msgs
	if len(p.tools) > 0 {
		tools := openAITools(req.Tools, p.tools)
		for i, d := range p.tools {
			tools[i]["function"].(map[string]interface{})["description"] = treeText(d)
		}
		body["tools"] = prependRunStampToolOpenAI(tools, stamp)
		body["tool_choice"] = "auto"
	}
}

// setOpenAIReplayOptions sets the body fields that ask an OpenAI-compatible
// server for usage reporting and name its reasoning settings.
func setOpenAIReplayOptions(body map[string]interface{}, stream bool, reasoningEffort, thinking string, sglang bool) {
	if sglang {
		body["return_cached_tokens_details"] = true
	}
	if stream {
		so := map[string]interface{}{"include_usage": true}
		if !sglang && openAIContinuousUsage.Load() {
			// Per-chunk usage gives the decode-rate gate exact streamed token
			// counts (a delta can carry several tokens under spec decode).
			so["continuous_usage_stats"] = true
		}
		body["stream_options"] = so
	}
	if value, ok := llm.ResolveReasoningEffort(llm.ReasoningEffort(reasoningEffort)); ok {
		body["reasoning_effort"] = value
	}
	if thinking != "" {
		body["thinking"] = thinking
	}
}
