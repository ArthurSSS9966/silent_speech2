// One isolated replay turn; only the test harness generates the confirmation.
"use strict";
const { Conversation } = require("../mona_runtime/web/assistant/loop.js");
const rl = require("node:readline").createInterface({input: process.stdin});
const send = data => console.log(JSON.stringify(data));
let resolveAnswer, confirming;
const conversation = new Conversation({
  timeout: 180000, stopAudio() {},
  ask: ({question}) => new Promise(resolve => { resolveAnswer = resolve; send({question}); }),
  say: answer => {send({say: answer});}
});
rl.on("line", async line => {
  try {
    const msg = JSON.parse(line);
    if (msg.event && conversation.arm("raw-replay", msg.event.phrase_id) &&
        conversation.receive(msg.event) && conversation.state === "review") send({review: true});
    else if (msg.confirm === true && conversation.state === "review") confirming = conversation.confirm(true);
    else if (typeof msg.answer === "string" && resolveAnswer) {
      resolveAnswer(msg.answer);
      if (!await confirming) throw Error("Confirmation failed");
      rl.close();
    } else throw Error("Invalid transition");
  } catch (err) { console.error(err.message); process.exit(1); }
});
