// Run with: node --test tests/
const test = require("node:test");
const assert = require("node:assert");
const { Segmenter, makePauseController, resample, startHandsFree } = require("../app/static/handsfree.js");

const RATE = 48000, N = 2048;                 // each frame ≈ 42.7 ms
const quiet = () => new Float32Array(N).fill(0.001);
const loud = () => new Float32Array(N).fill(0.2);
const run = (seg, frames) => frames.map((f) => seg.push(f, RATE)).filter(Boolean);

test("silence only yields no utterance and preroll remains bounded", () => {
  const seg = new Segmenter();
  assert.deepStrictEqual(run(seg, Array.from({ length: 100 }, quiet)), []);
  assert.ok(seg.preroll.length <= seg.prerollFrames);
});

test("speech followed by sufficient silence commits an utterance with preroll", () => {
  const seg = new Segmenter();
  const frames = [...Array(10).fill(0).map(quiet), ...Array(30).fill(0).map(loud), ...Array(25).fill(0).map(quiet)];
  const out = run(seg, frames);
  assert.strictEqual(out.length, 1);
  assert.ok(out[0].length >= 30 * N + 8 * N);   // 30 loud frames + 8 preroll frames
  assert.strictEqual(seg.speaking, false);      // reset and ready for next utterance
});

test("short noise below minSpeechMs is discarded", () => {
  const seg = new Segmenter();
  const frames = [loud(), ...Array(30).fill(0).map(quiet)];
  assert.deepStrictEqual(run(seg, frames), []);
});

test("brief pause within a sentence does not split the utterance", () => {
  const seg = new Segmenter();
  const frames = [...Array(15).fill(0).map(loud), ...Array(8).fill(0).map(quiet), ...Array(15).fill(0).map(loud), ...Array(25).fill(0).map(quiet)];
  assert.strictEqual(run(seg, frames).length, 1);   // 8 frames ≈ 340 ms < 800 ms
});

test("speech exceeding maxMs is forcefully cut", () => {
  const seg = new Segmenter({ maxMs: 1000 });
  const out = run(seg, Array.from({ length: 40 }, loud));
  assert.ok(out.length >= 1);
});

test("default maxMs allows 25s of continuous speech before force cut", () => {
  const seg = new Segmenter();
  const frameMs = (N / RATE) * 1000;
  const frames25s = Math.floor(25000 / frameMs);
  for (let i = 0; i < frames25s; i++) {
    assert.strictEqual(seg.push(loud(), RATE), null);
  }
  assert.strictEqual(seg.speaking, true);
  let out = null;
  for (let i = 0; i < 200 && !out; i++) out = seg.push(loud(), RATE);
  assert.ok(out);
  assert.ok(out.length / RATE <= 28.1);
});

test("pause followed by resume always returns AudioContext to running", async () => {
  let releaseSuspend;
  const ctx = {
    state: "running",
    resumed: 0,
    suspend() {
      ctx.state = "suspended";
      return new Promise((resolve) => { releaseSuspend = resolve; });
    },
    resume() {
      ctx.state = "running";
      ctx.resumed += 1;
      return Promise.resolve();
    },
  };
  let resets = 0;
  const control = makePauseController(ctx, () => { resets += 1; });
  control.pause();
  await new Promise((resolve) => setImmediate(resolve));
  assert.strictEqual(ctx.state, "suspended");
  control.resume();
  releaseSuspend();
  await new Promise((resolve) => setImmediate(resolve));
  assert.strictEqual(ctx.state, "running");
  assert.strictEqual(ctx.resumed, 1);
  assert.ok(resets >= 2);
});

test("startHandsFree handle pause/resume/stop stay wired after startup", async () => {
  const origNav = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  const origAC = globalThis.AudioContext;
  const origAWN = globalThis.AudioWorkletNode;
  const track = { stopped: false, stop() { this.stopped = true; } };
  const ctx = {
    sampleRate: 48000,
    destination: {},
    state: "suspended",
    audioWorklet: { addModule: async () => {} },
    async resume() { ctx.state = "running"; },
    async suspend() { ctx.state = "suspended"; },
    createMediaStreamSource() { return { connect() {} }; },
    createGain() { return { gain: { value: 1 }, connect(node) { return node; } }; },
    close() { ctx.closed = true; },
  };
  class MockAudioWorkletNode {
    constructor() { this.port = {}; }
    connect(node) { return node; }
  }
  Object.defineProperty(globalThis, "navigator", {
    value: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [track] }) } },
    configurable: true,
  });
  globalThis.AudioContext = class { constructor() { return ctx; } };
  globalThis.AudioWorkletNode = MockAudioWorkletNode;
  try {
    const handle = await startHandsFree({ onUtterance() {}, onLevel() {}, getThreshold() { return 0.015; } });
    handle.pause();
    await new Promise((resolve) => setImmediate(resolve));
    assert.strictEqual(ctx.state, "suspended");
    handle.resume();
    await new Promise((resolve) => setImmediate(resolve));
    assert.strictEqual(ctx.state, "running");
    handle.stop();
    assert.strictEqual(track.stopped, true);
    assert.strictEqual(ctx.closed, true);
  } finally {
    if (origNav) Object.defineProperty(globalThis, "navigator", origNav);
    else delete globalThis.navigator;
    if (origAC === undefined) delete globalThis.AudioContext;
    else globalThis.AudioContext = origAC;
    if (origAWN === undefined) delete globalThis.AudioWorkletNode;
    else globalThis.AudioWorkletNode = origAWN;
  }
});

test("resample 48k -> 16k preserves duration and values", () => {
  const out = resample(new Float32Array(48000).fill(0.5), 48000, 16000);
  assert.strictEqual(out.length, 16000);
  assert.ok(Math.abs(out[100] - 0.5) < 1e-6);
  assert.strictEqual(resample(new Float32Array(10), 16000, 16000).length, 10);
});
