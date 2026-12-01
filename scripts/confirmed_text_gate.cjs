// Text-only bench bridge to the unchanged product consent controller.
"use strict";
const {Conversation} = require("../mona_runtime/web/assistant/loop.js");
const assert = require("node:assert/strict");
const lines = require("node:readline").createInterface({input: process.stdin});
const send = data => console.log(JSON.stringify(data));
let calls=0, finish, pending, seeded, armed;
const chat = new Conversation({timeout:200000, stopAudio(){},
  say(){ throw Error("Unexpected playback"); },
  ask: ({question,history}) => {
    if (seeded !== undefined) return seeded;
    ++calls;
    return new Promise(resolve => {finish=resolve;send({question,history});});
  }
});
lines.on("line", async line => {
  try {
    const msg = JSON.parse(line);
    if(msg.event && !armed){
      armed=true;
      const e=msg.event;
      // Exercise cancel with a copy first; not a single provider call is allowed.
      const neg = new Conversation({ask(){throw Error("Unconfirmed dispatch");},stopAudio(){},say(){}});
      assert(neg.arm(e.session,e.phrase_id));assert(neg.receive({...e,type:"partial"}));
      assert(!await neg.confirm(false));neg.cancel();assert(!await neg.confirm(false));
      for(let i=0;i<msg.history.length;i++){
        const [question,answer]=msg.history[i];
        assert(chat.arm(e.session,i));
        assert(chat.receive({...e, phrase_id:i, text:question}));
        seeded=answer;assert(await chat.confirm(false));seeded=undefined;
      }
      assert(chat.arm(e.session,e.phrase_id));
      assert(!await chat.confirm(false));
      assert(chat.receive(e)); assert.equal(chat.state,"review");assert.equal(calls,0);
      send({review:true, calls});
    } else if(msg.confirm===true && chat.state==="review"){
      pending=chat.confirm(false);
    } else if(typeof msg.answer==="string" && finish){
      assert(!await chat.confirm(false));finish(msg.answer);
      assert(await pending);assert(!await chat.confirm(false));assert.equal(calls,1);
      send({display:chat.answer,calls,requestId:chat.requestId});lines.close();
    } else throw Error("Invalid bench transition");
  } catch(e) {console.error(e.message);process.exit(1);}
});
