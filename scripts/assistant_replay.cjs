// Run from the MONA root. Only --validate supplies synthetic confirmation clicks.
"use strict";
const fs = require("node:fs"), path = require("node:path"), assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const readline = require("node:readline");
const {Conversation} = require("../mona_runtime/web/assistant/loop.js");
const root = path.resolve(__dirname, "..");
const validate = process.argv.includes("--validate");
async function main() {
  const out = fs.mkdtempSync(path.join(root, "reports", "assistant-real-"));
  console.log("Evidence:", out);
  const stderr = fs.openSync(path.join(out,"worker.log"),"wx");
  const p = spawn(path.join(root,".conda/mona_train/python.exe"),
    ["-u","-m","mona_runtime.assistant_replay_worker",out],
    {cwd:root,windowsHide:true,stdio:["pipe","pipe",stderr],
      env:{...process.env,CUDA_VISIBLE_DEVICES:"-1",OMP_NUM_THREADS:"2",MKL_NUM_THREADS:"2",PYTHONUTF8:"1"}});
  fs.closeSync(stderr);
  const pending = new Map();
  let initial, rejectReady, id=0;
  const ready = new Promise((r,j)=>{initial=r;rejectReady=j;});
  const exited = new Promise(resolve => p.once("close", resolve));
  function fail(err) {
    rejectReady(err);
    for (const v of pending.values()) v.reject(err);
    pending.clear();
  }
  p.on("error", fail);
  p.on("exit", code=>fail(Error("Local worker exited ("+code+"); see worker.log")));
  readline.createInterface({input:p.stdout}).on("line", line=>{
    if (!line.startsWith("BENCH ")) return;
    const m=JSON.parse(line.slice(6));
    if(m.ready) return initial(m);
    const waiter=pending.get(m.id);
    if(!waiter) return;
    pending.delete(m.id);
    if(m.error) waiter.reject(Error(m.error)); else waiter.resolve(m.result);
  });
  function call(op, data={}) {
    return new Promise((resolve,reject)=>{
      const key=++id; pending.set(key,{resolve,reject});
      p.stdin.write(JSON.stringify({...data,op,id:key})+"\n");
    });
  }
  const rows=[]; let startup;
  function save() { fs.writeFileSync(path.join(out,"timings.json"),JSON.stringify({
    confirmation:validate?"automated test click":"operator", hardware:"paced development recording",
    decoder:"CPU FP32, final only", acoustic_onset_measured:false,startup,rows},null,2)); }
  let terminal;
  try {
    startup=await ready;save();console.log("Ready:",startup);
    if(!validate) terminal=require("node:readline/promises").createInterface({input:process.stdin,output:process.stdout});
    const phases=validate?["verification","timing"]:["interactive"];
    let serial=0;
    for (const phase of phases) {
      let response, played, stopped, last;
      const chat=new Conversation({timeout:240000,
        ask:async ({question,history})=>{
          try { response=await call("ask",{question,history});return response.answer; }
          catch(e) { console.error("Local provider:",e.message);throw e; }
        },
        stopAudio:()=>{stopped=call("stop");}, say:answer=>{played=call("play",{answer});}});
      for(let i=0;i<2;i++) {
        assert.ok(chat.arm("raw-replay",serial));
        const stop=await stopped;
        if(i) {
          last.interrupt=stop;save();
          if(validate) assert.ok(stop.was_active && stop.remaining_s>0.1,"First answer must still be playing at interruption");
        }
        const raw=await call("replay",{index:i,phrase:serial++});
        assert.ok(chat.receive(raw.event));assert.equal(chat.state,"review");
        console.log("Candidate:",raw.event.text);
        if(!validate && (await terminal.question("Send this exact transcript? [yes/no] ")).trim()!=="yes") {
          chat.cancel();await stopped;break;
        }
        assert.ok(await chat.confirm(true),chat.notice);
        assert.equal(response.history_turns,i);
        const a=await played;
        console.log("Answer:",response.answer);
        const ms=(x,y)=>Math.round((x-y)*1000);
        const row={phase,recording:raw.recording,fixture_sha256:raw.fixture_sha256,
          text:raw.event.text,answer:response.answer,history_turns:i,model:response.model,
          device:a.device,model_load_ms:response.model_load_ms,recording_s:raw.paced_seconds,
          endpoint_final_ms:ms(raw.final,raw.endpoint),final_confirm_ms:ms(response.confirm,raw.final),
          confirm_first_token_ms:ms(response.first,response.confirm),confirm_answer_ms:ms(response.ready,response.confirm),
          tts_ms:Math.round(a.synthesis_s*1000),confirm_dac_ms:ms(a.dac,response.confirm),
          endpoint_dac_ms:ms(a.dac,raw.endpoint),audio_duration_s:a.duration};
        assert.ok(a.dac>=response.ready && response.ready>=response.first && response.first>=response.confirm);
        rows.push(row);last=row;save();
        if(!i) {
          if(validate) await new Promise(r=>setTimeout(r,400));
          else await terminal.question("Press Enter to interrupt and replay recording two. ");
        } else {
          row.drain=await call("drain");save();
          assert.ok(row.drain.completed && row.drain.inactive,"Second answer did not finish");
        }
      }
    }
    if(validate) assert.equal(rows.length,4);
    console.log("Completed:",rows.length,"turns");
  } finally {
    terminal?.close();p.stdin.end();await exited;
  }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
