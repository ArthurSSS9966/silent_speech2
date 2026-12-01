// Produce a single lane's confirmed text ledger without model, speaker or microphone I/O.
"use strict";
const {Conversation} = require("../mona_runtime/web/assistant/loop.js");
const assert = require("node:assert/strict");
const fs = require("node:fs");
async function main(){
  const events=JSON.parse(fs.readFileSync(0,"utf8")), result=[];
  let sent=0, text=null, spoken=0;
  const c=new Conversation({stopAudio(){},say(){spoken++;},ask:({question})=>{
    sent++; text=question; return "Local capture receipt.";
  }});
  for(const e of events){
    const before=sent;
    assert(c.arm(e.session,e.phrase_id));assert(!await c.confirm(false));
    assert(c.receive(e));assert.equal(sent,before);
    if(c.state==="rejected"){assert(!await c.confirm(false));result.push(null);continue;}
    assert.equal(c.state,"review");assert(await c.confirm(false));assert(!await c.confirm(false));
    assert.equal(sent,before+1);assert.equal(text,e.text);result.push(text);
  }
  assert.equal(spoken,0);console.log(JSON.stringify(result));
}
main().catch(e=>{console.error(e.message);process.exitCode=1;});
