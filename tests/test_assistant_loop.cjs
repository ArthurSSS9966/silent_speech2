"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {Conversation, demoReply} = require("../mona_runtime/web/assistant/loop.js");
const event = (over = {}) => ({schema:1, type:"final", session:"s", phrase_id:0,
  revision:2, text:"What is opportunity cost?", abstained:false, speakable:true, ...over});
function setup(ask, options = {}) {
  const said = [], requests = [], stops = [];
  const c = new Conversation({ask: x => {requests.push(x); return ask ? ask(x) : "Answer.";},
    say: text => {said.push(text);}, stopAudio: () => stops.push(1), ...options});
  return {c, requests, said, stops};
}
function ready(c, phrase = 0, text) {
  assert.ok(c.arm("s", phrase));
  assert.ok(c.receive(event({phrase_id:phrase, ...(text === undefined ? {} : {text})})));
}
test("unarmed, wrong session, wrong phrase, stale revision and partial cannot send", async () => {
  const {c, requests} = setup();
  assert.equal(c.receive(event()), false);
  c.arm("s", 0);
  for (const e of [event({schema:2}), event({session:"other"}), event({phrase_id:1})])
    assert.equal(c.receive(e), false);
  c.receive(event({type:"partial", revision:2, speakable:false}));
  assert.equal(c.receive(event()), false);
  assert.equal(await c.confirm(true), false);
  assert.equal(requests.length, 0);
});
test("duplicate confirm dispatches once, and only the answer is spoken", async () => {
  const {c, requests, said} = setup();
  ready(c);
  assert.equal(c.receive(event({revision:3,text:"changed"})), false);
  const first = c.confirm(true);
  assert.equal(await c.confirm(true), false);
  assert.ok(await first);
  assert.deepEqual(said, ["Answer."]);
  assert.equal(requests.length, 1);
  assert.deepEqual(Object.keys(requests[0]).sort(), ["history","question","signal"]);
  assert.equal(c.arm("s", 0), false);
});
test("abstained, oversized, empty and non-speakable finals are rejected", async () => {
  for (const over of [{abstained:true}, {text:"x".repeat(1201)}, {text:" "}, {speakable:false}]) {
    const {c, requests} = setup();
    c.arm("s", 0); c.receive(event(over));
    assert.equal(c.state, "rejected");
    assert.equal(await c.confirm(true), false);
    assert.equal(requests.length, 0);
  }
});
test("new input stops playback and discards a late reply even if provider ignores abort", async () => {
  let resolve;
  const {c, requests, said, stops} = setup(() => new Promise(r => {resolve = r;}));
  ready(c); const first = c.confirm(true);
  ready(c, 1); resolve("Old reply");
  assert.equal(await first, false);
  assert.equal(requests[0].signal.aborted, true);
  assert.deepEqual(said, []); assert.deepEqual(c.turns, []); assert.ok(stops.length >= 2);
});
test("discarded finals never send; timeout rejects late output; next turn can recover", async () => {
  let resolve;
  const {c, requests, said} = setup(() => new Promise(r => {resolve = r;}), {timeout:10});
  ready(c); c.cancel(); assert.equal(await c.confirm(), false); assert.equal(requests.length, 0);
  ready(c, 1); const first = c.confirm(true);
  await new Promise(r => setTimeout(r, 30));
  assert.equal(c.state, "error"); resolve("Too late");
  assert.equal(await first, false); assert.deepEqual(said, []);
  ready(c, 2); assert.equal(c.state, "review");
});
test("only completed turns carry context; muted answers stay silent; clear drops history", async () => {
  const {c, requests, said} = setup(demoReply);
  ready(c); await c.confirm(false);
  ready(c, 1, "Give me an example."); await c.confirm(false);
  assert.match(c.answer, /paid shift/); assert.equal(requests[1].history.length, 1);
  assert.deepEqual(said, []); c.clear(); assert.deepEqual(c.turns, []);
});
test("provider and playback failures are distinct", async () => {
  const {c, said} = setup(() => {throw Error();});
  ready(c); assert.equal(await c.confirm(true), false); assert.deepEqual(said, []);
  const {c:d} = setup(undefined, {say:() => {throw Error();}});
  ready(d); assert.ok(await d.confirm(true)); assert.match(d.notice, /unavailable/);
});
test("timeout settles even when a provider never returns", async () => {
  const {c} = setup(() => new Promise(() => {}), {timeout:5});
  ready(c); assert.equal(await c.confirm(), false);
  assert.equal(c.state, "error");
});
