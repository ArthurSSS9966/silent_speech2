const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const LatestSpeechPolicy = require('../mona_runtime/web/latest-speech.js');
const interrupted = [], dropped = [];
const policy = new LatestSpeechPolicy(e=>interrupted.push(e), e=>dropped.push(e));
policy.handle({type:'started',session:'s'});
policy.handle({type:'partial',session:'s',phrase_id:0,text:'revisable'});
assert.equal(interrupted.length,1);
const final = {type:'final',session:'s',phrase_id:0,text:'first',speakable:true};
policy.handle(final); policy.handle(final);
assert.equal(interrupted.length,2);
assert.equal(policy.handle({type:'audio',session:'s',phrase_id:0}),true);
policy.handle({...final,phrase_id:1,text:'next'});
assert.equal(interrupted.length,3);
assert.equal(policy.handle({type:'audio',session:'s',phrase_id:0}),false);
assert.equal(policy.handle({type:'audio',session:'old-session',phrase_id:1}),false);
assert.equal(policy.handle({type:'audio',session:'s',phrase_id:1}),true);
policy.handle({...final,phrase_id:2,text:'',speakable:false});
assert.equal(interrupted.length,3);
assert.equal(dropped.length,2);

// A rejected play() promise from an interrupted player must not erase the new one.
const source=fs.readFileSync('mona_runtime/web/index.html','utf8');
const functions=source.slice(source.indexOf('async function playNext()'),source.indexOf('function send(value)'));
const players=[];
const scope=vm.createContext({
  $:()=>({}), window:{}, log:()=>{},
  Audio:class {
    constructor(url){this.url=url;players.push(this);}
    play(){return new Promise((resolve,reject)=>{this.resolve=resolve;this.reject=reject;});}
    pause(){this.paused=true;}
  },
});
vm.runInContext('let playing=null,muted=false,audioQueue=[],lastAudio=null;'+functions,scope);
(async()=>{
  const first=vm.runInContext("audioQueue.push({url:'old',phrase_id:0});playNext()",scope);
  const staleEnded=players[0].onended;
  vm.runInContext("cancelAudio();audioQueue.push({url:'new',phrase_id:1});playNext()",scope);
  players[0].reject(Error('interrupted'));
  await first;
  assert.equal(vm.runInContext('playing.url',scope),'new');
  staleEnded();
  assert.equal(vm.runInContext('playing.url',scope),'new');
  assert.equal(players[0].paused,true);
  players[1].resolve();
  console.log('Latest-final selection, stale audio rejection, duplicate/partial safety and interrupted-player race checks passed.');
})().catch(e=>{console.error(e);process.exitCode=1;});
