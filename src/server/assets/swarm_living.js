/* The bots on the landing page. They live around a phone that plays a Short: they watch it, react to it, and can be picked up, thrown and clicked.
   Each one decides for itself what to do next. Decoration: without this script the page still shows the phone. Needs swarm_bots.js. y is where its shadow would touch the ground. Units are CSS pixels and seconds. */
const living=()=>{
const $=q=>document.querySelector(q),cv=$('#world');if(!cv)return;const g=cv.getContext('2d'),video=$('.phone video'),K=1.15,Z=1.16*K,/* K: how much bigger than first drawn; everything that is measured on a bot goes with it */G=2300,R=Math.random,pick=a=>a[Math.floor(R()*a.length)],cl=(x,a,b)=>Math.max(a,Math.min(b,x)),still=matchMedia('(prefers-reduced-motion: reduce)').matches;
let W=0,H=0,ph,scr,strip,film,floorY,rest=0,tops=[];
function measure(){const s=e=>{const r=$(e).getBoundingClientRect();return{l:r.left+scrollX,r:r.right+scrollX,t:r.top+scrollY,b:r.bottom+scrollY}};ph=s('.phone');scr=s('.screen');strip=s('.home-split .mcp-strip');floorY=s('.floor').t;W=document.documentElement.clientWidth;film=$('.watch-frame')&&s('.watch-frame');H=film?film.b+30:floorY+70;rest=film?film.t+40:H+40;const d=Math.min(2,devicePixelRatio||1);cv.width=W*d;cv.height=H*d;cv.style.width=W+'px';cv.style.height=H+'px';g.setTransform(d,0,0,d,0,0);
 tops=[{n:'floor',l:0,r:W,y:floorY},{n:'phone',l:ph.l+22,r:ph.r-22,y:ph.t+1},{n:'strip',l:strip.l+4,r:strip.r-4,y:strip.t}];if(film)tops.push({n:'film',l:film.l+16,r:film.r-16,y:film.t+1})}
const bots=['newbie','laugh','casual','fan','impatient','pacing','referee','ending'].map((id,i)=>({id,x:0,y:0,vx:0,vy:0,dir:1,st:'idle',left:R()*2,on:null,rot:0,squash:0,f:R()*18,to:0,size:1,dizzy:0}));
const bits=[];const puff=(x,y,n,cols,up=260,spread=220)=>{for(let i=0;i<n;i++)bits.push({x,y,vx:(R()-.5)*spread,vy:-up*(.4+R()*.8),c:pick(cols),s:3+R()*4,t:0,life:.9+R()*.5})};
const midX=()=>(ph.l+ph.r)/2,near=(b,d)=>bots.filter(o=>o!==b&&o.on&&o.on===b.on&&Math.abs(o.x-b.x)<d);
/* ---- the phone: it can be pushed and hit, and springs back ---- */
const tilt={a:0,v:0},knock=v=>{tilt.v=cl(tilt.v+v,-1.3,1.3)};let likes=0,liked;
function like(x,y){/* x, y: where on the screen the heart appears */likes++;const l=$('.ph-like');l.classList.add('on');l.querySelector('span').textContent=likes;clearTimeout(liked);liked=setTimeout(()=>l.classList.remove('on'),2500);const h=l.querySelector('svg').cloneNode(true);h.setAttribute('class','ph-heart');if(x!==undefined){h.style.left=x+'px';h.style.top=y+'px'}$('.screen').append(h);h.animate([{transform:'scale(0) rotate(-20deg)',opacity:1},{transform:'scale(1.25) rotate(8deg)',opacity:1,offset:.35},{transform:'scale(1) rotate(0)',opacity:1,offset:.6},{transform:'scale(1.1) translateY(-70px)',opacity:0}],{duration:1100,easing:'ease-out'}).onfinish=()=>h.remove()}
/* the visitor likes it: the button, or clicks on the video. A few small hearts fly, and somebody close by is happy about it */
function visitorLikes(px,py,x,y){like(x,y);for(let i=0;i<7;i++)bits.push({x:px+(R()-.5)*20,y:py,vx:(R()-.5)*150,vy:-70-R()*150,c:pick(['#ff3d5a','#ff7a90']),s:12+R()*9,t:0,life:.9+R()*.4,g:130,note:'♥'});fans().sort(()=>R()-.5).slice(0,2).forEach((b,i)=>setTimeout(()=>free(b)&&hop(b,190+R()*60),120+i*170))}
$('.ph-like').addEventListener('click',e=>{e.stopPropagation();const q=$('.ph-like').getBoundingClientRect();visitorLikes(q.left+scrollX+21,q.top+scrollY+16)});$('.ph-like').addEventListener('dblclick',e=>e.stopPropagation());
/* two quick clicks are the first like; after that every single click is one more, until the visitor pauses for LIKE_MS. Counted here because phones do not report double taps reliably */
const LIKE_MS=2500;let lastClick=-1e9,likeUntil=0;
$('.screen').addEventListener('click',e=>{const t=performance.now(),two=t-lastClick<400;lastClick=t;if(!two&&t>likeUntil)return;likeUntil=t+LIKE_MS;const q=$('.screen').getBoundingClientRect();visitorLikes(e.pageX,e.pageY,e.clientX-q.left,e.clientY-q.top)});
/* what happens in the video, in seconds: somebody is beaten, the bombs go off, Piper only walks */
const MOMENTS=[[4.6,'win'],[5.4,'slow'],[8.8,'win'],[9.4,'slow'],[14.5,'boom'],[18.5,'win']];let seen=0;
const free=b=>b&&b.on&&!['held','inside','splat','nap'].includes(b.st),fans=()=>bots.filter(b=>free(b)&&(b.st==='watch'||b.on.n==='phone'||Math.abs(b.x-midX())<270));
function moment(k){const c=fans();
 if(k==='win'){c.sort(()=>R()-.5).slice(0,2).forEach((b,i)=>setTimeout(()=>free(b)&&hop(b,170+R()*70),i*260));if(R()<.18)like()}
 else if(k==='boom'){knock(R()<.5?-.2:.2);c.filter(b=>b.st!=='walk').slice(0,3).forEach((b,i)=>setTimeout(()=>free(b)&&hop(b,150+R()*60),i*60))}
 else{const im=bots.find(b=>b.id==='impatient');if(free(im)&&!busy()&&Math.abs(im.x-midX())<330&&R()<.15){im.want='swipe';if(im.on.n==='phone')hop(im,300);else leap(im,ph.l+60+R()*(ph.r-ph.l-120),ph.t)}else{const b=c.find(b=>b.st==='watch'&&b.on.n==='floor');if(b&&R()<.4)habit(b)}}}
function phone(dt){tilt.v+=(-tilt.a*130-tilt.v*3.4)*dt;tilt.a+=tilt.v*dt;$('.phone').style.transform=Math.abs(tilt.a)+Math.abs(tilt.v)>.0008?`rotate(${tilt.a}rad)`:'none';const t=video.currentTime;if(t<seen||t-seen>1.5)seen=t;for(const[m,k]of MOMENTS)if(m>seen&&m<=t)moment(k);seen=t}
/* ---- what a bot can do ---- */
const set=(b,st,left)=>{b.st=st;b.left=left};
function leap(b,x,y){b.user=0;/* a throw that ends at x, y */const up=Math.max(60,b.y-y+70),vy=Math.sqrt(2*G*up),t=vy/G+Math.sqrt(2*Math.max(0,up-(b.y-y))/G);b.vy=-vy;b.vx=(x-b.x)/t;b.dir=b.vx<0?-1:1;b.on=null;b.squash=-.25;set(b,'air',9)}
const walk=(b,x,fast)=>{b.to=cl(x,b.on.l+24,b.on.r-24);b.speed=(fast?62:27)*(.85+R()*.3);set(b,'walk',16)};
const hop=(b,v=250)=>{if(!b.on)return;b.vy=-v;b.vx=0;b.on=null;b.squash=-.2;set(b,'air',9)};
/* Calm on purpose: a bot mostly stands there and does small things. Only one of them at a time does something bigger (walk, climb, push, hide), and then the stage rests for a while. */
const LIFE={laugh:2.1,fan:1.7,impatient:1.5,newbie:1.1,pacing:.8,casual:.55,referee:.9};let restUntil=0,burst=null,burstEnd=0,burstNext=9;
const pep=b=>(LIFE[b.id]||1)*(burst===b?2:1);
function spells(){const t=now();if(burst&&t>burstEnd){burst=null;burstNext=t+6+R()*22}if(!burst&&t>burstNext){burst=pick(bots);burstEnd=t+7+R()*9;if(free(burst)&&burst.left>1)burst.left=.3}}
const now=()=>performance.now()/1000,busy=()=>now()<restUntil||bots.some(b=>b.id!==HOME&&['walk','push','peek'].includes(b.st)||(!b.on&&b.st==='air'));
/* small habits. Each bot has two of its own; the others are for everybody */
const OWN={referee:['card','tut','card'],casual:['munch','toss','share'],newbie:['wonder','tiptoe','wonder'],impatient:['tap','sigh','fret'],laugh:['giggle','juggle','roll'],fan:['wave','pump','pump'],doubter:['inspect','look'],pacing:['check','tut','check'],ending:['clap','check']},
 ALL=['look','stretch','yawn','sway','lean','sneeze','hum','twirl','pebble','nodoff','gaze','hiccup'],
 TIME={card:2.6,munch:3.2,toss:3.4,share:2.6,wonder:2.4,tiptoe:3.4,tap:2.6,sigh:2.2,fret:3.6,giggle:1.9,juggle:4.6,roll:3.4,wave:1.9,pump:2.2,inspect:3.4,check:2.6,tut:1.8,clap:1.2,look:2.8,stretch:1.9,yawn:2.3,sway:4.5,lean:6,sneeze:2.4,hum:4.6,twirl:1.5,pebble:2.2,nodoff:4.6,gaze:3.6,hiccup:2.4},
 FACE={munch:'happy',giggle:'happy',juggle:'up',roll:'happy',wave:'happy',pump:'happy',hum:'happy',twirl:'happy',gaze:'up',wonder:'up',share:'happy',clap:'happy',tut:'',yawn:'sleep',stretch:'happy'};
function habit(b){let h;do h=pick(R()<.5?OWN[b.id]:ALL);while(h===b.lastHabit);b.lastHabit=h;b.habit=h;b.h0=TIME[h];if(h==='lean'){const o=near(b,95)[0];if(!o){b.habit='sway'}else b.dir=o.x>b.x?1:-1}b.did=0;b.balls=0;if(h==='share'){const o=near(b,170)[0];if(!o)b.habit='munch';else{b.dir=o.x>b.x?1:-1;b.mate=o}}if((h==='inspect'||h==='tiptoe')&&b.on.n==='floor')b.dir=midX()<b.x?-1:1;set(b,'habit',b.h0)}
const SLEEPER='casual',CHASER='laugh',HOME='referee',DIRECTOR='ending';/* the director lives on the upper edge of the demo video, below the line the others stand on */const home=()=>film.r-(W<760?56:96);/* the referee lives on the phone. Taken away, he walks back slowly and climbs up the side */
function decide(b){b.behind=0;const at=b.on.n;
 if(b.id===DIRECTOR){if(at!=='film'){/* taken away: he jumps back down to his video */b.through=1;leap(b,home(),film.t);b.through=1}else{const r=R(),d=home()-b.x;if(Math.abs(d)>150||r<.16)walk(b,home()-R()*110);else r<.62?habit(b):set(b,'idle',2+R()*4)}return}
 if(at==='film'){/* somebody else was put down there: back up to the others */leap(b,b.x,floorY);return}
 if(b.id===SLEEPER&&at==='floor'){b.up=(b.up||0)+1;if(b.up>3){b.up=0;sleepy(b);return}R()<.6?habit(b):set(b,'idle',3+R()*4);return}
 if(b.id===CHASER&&at==='floor'&&fly.on&&!fly.bye){chase(b);return}
 if(b.id===HOME&&at==='floor'){b.after='climb';walk(b,b.x<midX()?ph.l-15:ph.r+15);b.left=1e9;return}
 if(b.id===HOME&&at==='phone'){const r=R();if(Math.abs(b.x-midX())>34)walk(b,midX());else if(r<.6)habit(b);else if(r<.68)walk(b,midX()+(R()-.5)*50);else set(b,'idle',2.5+R()*5);return}
 if(b.perch&&at==='strip'){/* sits at the right end of the address box, beside the text, until somebody picks him up */if(Math.abs(b.x-(strip.r-32))>6)walk(b,strip.r-32);else R()<.45?habit(b):set(b,'idle',2.5+R()*6);return}
 if(at==='strip'){leap(b,b.x+(R()-.5)*120,floorY);return}
 const p=pep(b);if(busy()||R()<.76-.06*p){/* a quiet moment, or a small habit; lively bots rest less */R()<.27+.17*p?habit(b):set(b,'idle',(3.2+R()*7.2)/p);return}
 restUntil=now()+5+R()*5;const r=R(),d=Math.abs(b.x-midX());
 if(at==='phone'){if(r<.5)walk(b,b.x+(R()<.5?-1:1)*(25+R()*40));else leap(b,cl(ph.l-50-R()*110,30,W-30),floorY);return}
 if(r<.46)walk(b,cl(b.x+(R()<.5?-1:1)*(50+R()*120),30,W-30));
 else if(r<.70){b.after='watch';walk(b,cl(b.x+cl(ph.l-40-R()*120-b.x,-170,170),30,W-30))}
 else if(r<.78&&d<330){b.after='push';walk(b,b.x<midX()?ph.l-24:ph.r+24)}
 else if(r<.86&&d<330){b.after='peek';b.behind=1;walk(b,b.x<midX()?ph.l-2:ph.r+2)}
 else if(r<.93&&d<300&&bots.filter(o=>o.on&&o.on.n==='phone').length<3)leap(b,ph.l+45+R()*(ph.r-ph.l-90),ph.t);
 else habit(b)}
/* the joker runs after the butterfly, a few steps at a time, and jumps for it */
function chase(b){const d=fly.x-b.x;b.dir=d<0?-1:1;if(fly.host===b)return set(b,'idle',1);if(Math.abs(d)<46&&R()<.7){hop(b,330+R()*120);return}walk(b,b.x+cl(d,-120,120));b.speed=52;b.after='chase'}
/* first a yawn, then it lies down */
function sleepy(b){b.habit='yawn';b.h0=TIME.yawn;b.want='nap';set(b,'habit',b.h0)}
/* a click: everyone has a trick of their own */
function swipe(){video.animate([{transform:'none'},{transform:'translateY(-100%)'}],{duration:220,easing:'ease-in'}).onfinish=()=>{video.currentTime=R()*12;video.animate([{transform:'translateY(100%)'},{transform:'none'}],{duration:300,easing:'cubic-bezier(.2,.9,.3,1)'})}}
let slow;function trick(b){const y=b.y-70;hop(b,520);
 ({casual:()=>puff(b.x,y,26,['#fff0b0','#ffe07a','#ffffff'],420,300),laugh:()=>puff(b.x,y,36,['#4c7dff','#e5384f','#ffd23f','#46c78c'],520,420),newbie:()=>{b.spin=1},impatient:swipe,
 fan:()=>{like();bots.forEach((o,i)=>o!==b&&setTimeout(()=>o.on&&o.st!=='held'&&hop(o,190+R()*80),90+i*90))},doubter:()=>{b.want='watch'},
 pacing:()=>{video.playbackRate=2;$('.ph-fast').classList.add('on');clearTimeout(slow);slow=setTimeout(()=>{video.playbackRate=1;$('.ph-fast').classList.remove('on')},3500)},ending:()=>puff(b.x,y,24,['#ffc533','#1a2238','#c9d2ea'],420,300)})[b.id]()}
/* somebody copied the address: everybody is happy, also the one who sleeps. Three jumps each, one after the other, and confetti */
let partyEnd=0;function party(){if(still)return;partyEnd=now()+2.5;bots.forEach((b,i)=>{for(let k=0;k<3;k++)setTimeout(()=>{if(!b.on||['held','inside','splat','climb'].includes(b.st))return;b.after=b.want=0;b.dir=k%2?-b.dir:b.dir;hop(b,[430,340,390][k]+R()*70);if(k!==1)puff(b.x,b.y-60*K,13,['#f97316','#ffc533','#8fa3ea','#46c78c','#ff5d7a'],430,320)},i*55+k*620)})}
$('.home-split').addEventListener('copied',party);/* only for the button up here; the one at the end of the page has its own row */
/* u runs from 0 to 1 while the habit lasts, e fades it in and out */
const io=u=>{u=cl(u,0,1);return u*u*(3-2*u)};
function play(b,dt){b.face=undefined;const u=cl(1-b.left/b.h0,0,1),e=Math.max(0,Math.sin(Math.PI*u))**.6,w=Math.sin,t=u*b.h0;b.sq=0;b.lift=0;
 switch(b.habit){
 case'munch':b.sq=Math.max(0,w(t*9))*.05*e;if(R()<dt*1.6)bits.push({x:b.x+(R()-.5)*8,y:b.y-74,vx:(R()-.5)*26,vy:-55-R()*35,c:pick(['#fff0b0','#ffe07a']),s:4,t:0,life:.55,g:380});return w(t*4.5)*.03*e;
 case'giggle':b.sq=Math.abs(w(t*17))*.055*e;b.lift=Math.abs(w(t*17))*1.6*e;return w(t*17)*.035*e;
 case'wave':b.lift=Math.max(0,w(t*7))*2.5*e;return w(t*7)*.13*e;
 case'wonder':return .17*e+w(t*2.2)*.03*e;
 case'inspect':b.lift=-.6*e;return b.dir*(.13+w(t*1.6)*.05)*e;
 case'check':b.sq=.03*e;return b.dir*.12*e;
 case'tap':b.sq=Math.max(0,w(t*10))**3*.05*e;return 0;
 case'clap':b.sq=w(Math.min(1,u*2)*Math.PI)*.08;return b.dir*.07*e;
 case'sigh':b.sq=(u<.4?-w(u/.4*Math.PI/2)*.06:w((u-.4)/.6*Math.PI)*.1);return 0;
 case'yawn':b.sq=-.09*e;return -b.dir*.09*e;
 case'stretch':b.sq=-.13*e;b.lift=2*e;return w(t*2.6)*.04*e;
 case'toss':{/* throws one up, follows it, catches it */if(t>.9&&!b.did){b.did=1;bits.push({x:b.x+3,y:b.y-72,vx:0,vy:-250,c:'#ffe07a',s:6,t:0,life:1.24,g:400,solid:1})}if(t>2.15&&b.did===1){b.did=2;b.squash=.13}b.face=t<.9?'':t<2.15?'up':'happy';return 0}
 case'share':if(t>.7&&b.did<3&&t>.7+b.did*.28){b.did++;const o=b.mate,d=o.x-b.x;bits.push({x:b.x+b.dir*14,y:b.y-46,vx:d/.62,vy:-118,c:'#ffe07a',s:5,t:0,life:.6,g:380,solid:1})}if(t>1.5&&b.mate&&free(b.mate)&&b.mate.st!=='walk'&&!b.mate.fed){b.mate.fed=1;b.mate.dir=-b.dir;b.mate.habit='munch';b.mate.did=0;b.mate.h0=2;set(b.mate,'habit',2);const o=b.mate;setTimeout(()=>o.fed=0,4000)}return b.dir*.12*e;
 case'tiptoe':if(Math.abs(b.x-midX())<360&&b.on.n==='floor'&&Math.abs(b.x-midX())>150)b.x+=b.dir*9*dt;b.sq=-.09*e;b.face='wide';return b.dir*.1*e+w(t*9)*.025*e;
 case'fret':{/* a few steps this way, a few steps back */const d=w(u*Math.PI*4)>0?1:-1;b.dir=d;b.x=cl(b.x+d*34*dt,b.on.l+20,b.on.r-20);b.f+=dt*5;return d*.09*e}
 case'juggle':for(let i=0;i<3;i++){const q=(t*1.15+i/3)%1;b.balls=b.balls||[];b.balls[i]=[(q*2-1)*17,-62-Math.sin(q*Math.PI)*34,['#4c7dff','#e5384f','#46c78c'][i]]}b.ballA=e;return w(t*7.2)*.035*e;
 case'roll':/* laughs so much that it falls over */b.sq=Math.abs(w(t*15))*.05*e;b.down=u<.2?io(u/.2):u>.8?io((1-u)/.2):1;return b.dir*1.42*b.down+w(t*15)*.07*b.down;
 case'pump':b.lift=Math.max(0,w(t*8.6))*6*e;b.sq=-Math.max(0,w(t*8.6))*.05*e;return -b.dir*.07*e;
 case'card':b.card=e;b.lift=Math.max(0,w(u*Math.PI))*2;return b.dir*.06*e;
 case'tut':return w(t*10.5)*.075*e;
 case'sneeze':if(t>1.35&&!b.did){b.did=1;b.squash=.3;for(let i=0;i<7;i++)bits.push({x:b.x+b.dir*18,y:b.y-38,vx:b.dir*(60+R()*110),vy:-20-R()*60,c:'#cdd7ef',s:3,t:0,life:.45,g:260});near(b,150).filter(o=>o.st==='idle'||o.st==='watch').forEach(o=>{o.dir=o.x<b.x?1:-1;o.startle=.9})}b.face=t<1.35?'sleep':t<1.75?'wide':'';return t<1.35?-b.dir*.2*io(t/1.3)+w(t*26)*.012:b.dir*.22*Math.exp(-(t-1.35)*4);
 case'hiccup':{const k=[.35,1.2,1.95].filter(q=>t>q).length;if(k>b.did){b.did=k;b.squash=-.16;b.hic=.16}b.hic=Math.max(0,(b.hic||0)-dt);b.lift=b.hic*30;b.face=b.hic?'wide':'';return 0}
 case'hum':if(R()<dt*1.5)bits.push({x:b.x+b.dir*16,y:b.y-58,vx:b.dir*8+(R()-.5)*8,vy:-26,c:'#8d9dd0',s:15,t:0,life:1.5,g:-4,note:R()<.5?'♪':'♫'});b.sq=Math.max(0,w(t*6.3))*.03*e;return w(t*3.15)*.08*e;
 case'twirl':{const q=Math.floor(u*6);if(q!==b.did){b.did=q;b.dir*=-1}b.lift=w(u*Math.PI)*5;return 0}
 case'pebble':if(t>.75&&!b.did){b.did=1;bits.push({x:b.x+b.dir*20,y:b.on.y-3,vx:b.dir*150,vy:-70,c:'#9aa5bd',s:6,t:0,life:2,g:520,floor:b.on.y-3,solid:1})}b.face=t>.75?(b.dir>0?'right':'right'):'';return t<.75?-b.dir*.14*io(t/.6):b.dir*.16*Math.exp(-(t-.75)*3.5);
 case'nodoff':{/* the head sinks, then it catches itself */const q=(u*2)%1;b.face=q<.72?(q>.2?'sleep':''):u>.5||q<.86?'wide':'';b.sq=q<.72?.09*io(q/.72):0;return q<.72?b.dir*.17*io(q/.72):0}
 case'gaze':return -b.dir*.06*e;
 case'sway':return w(t*2)*.055*e;
 case'lean':b.sq=.02*e;return b.dir*.15*e;
 case'look':if(u>.12&&u<.5&&!b.turned){b.dir*=-1;b.turned=1}if(u>.6&&b.turned){b.dir*=-1;b.turned=0}return 0;
 case'blink':return 0}return 0}
/* ---- one step of the world ---- */
function land(b,p,v){b.through=0;b.y=p.y;b.on=p;b.vy=0;b.squash=cl(v/2600,.08,.42);if(v>1150){b.dizzy=2.2;puff(b.x,b.y,10,['#c9d2ea','#dfe4f2'],110,260);near(b,170).forEach(o=>hop(o,200+R()*160))}
 if(Math.abs(b.vx)>90&&v>500){b.vx*=.45;set(b,'slide',.7)}else{b.vx=0;if(b.want==='swipe'){b.want=0;if(p.n==='phone'){swipe();knock(.25)}}if(b.want==='watch'){b.want=0;b.after='watch';if(p.n==='floor'){walk(b,ph.l-40,true);return}}set(b,'idle',b.dizzy||.3+R()*1.2)}}
function step(b,dt){b.f+=dt*(b.st==='walk'?9:b.st==='held'?20:b.st==='nap'?2.5:4.6+1.5*(LIFE[b.id]||1));b.squash*=Math.exp(-dt*11);if(b.st!=='habit'){b.balls=0;b.card=0;b.down=0;b.face=undefined;b.sq=(b.sq||0)*Math.exp(-dt*9);b.lift=(b.lift||0)*Math.exp(-dt*9);b.turned=0}b.dizzy=Math.max(0,b.dizzy-dt);b.left-=dt;let lean=0;
 if(b.st==='held'){b.low=0;b.balls=0;b.face=undefined;const k=1-Math.exp(-dt*22),ox=b.x;b.x+=(mouse.x-b.gx-b.x)*k;b.y+=(mouse.y-b.gy-b.y)*k;b.sway=(b.sway||0)*Math.exp(-dt*8)+(b.x-ox)*.012;b.rot+=(cl(b.sway,-.9,.9)-b.rot)*Math.min(1,dt*14);return}
 if(b.st==='splat'){/* flat on the glass, sliding down */b.rot+=(b.lie-b.rot)*Math.min(1,dt*16);b.squash=.42;if(b.left<1)b.y+=(60+(1-b.left)*230)*dt;if(b.y>scr.b-6||b.left<-.9){b.vx=0;b.vy=0;b.dizzy=2;set(b,'air',9)}return}
 if(b.st==='climb'){/* pulls himself up bit by bit, rests a moment, goes on */b.f+=dt*3;const q=(b.f*.17)%1;b.squash=q<.55?-.08*Math.sin(q/.55*Math.PI):.05;if(q<.55)b.y-=58*dt;b.x=b.hx+b.dir*2*Math.sin(b.f*.5);b.rot+=(b.dir*.13+Math.sin(b.f*.9)*.05-b.rot)*Math.min(1,dt*8);if(b.y<=ph.t+16){b.on=tops[1];b.vx=0;b.y=ph.t+1;b.x=cl(b.x,ph.l+30,ph.r-30);b.squash=.15;walk(b,midX())}return}
 if(b.st==='inside'){b.size+=(.62-b.size)*Math.min(1,dt*9);b.y+=(scr.b-14-b.y)*Math.min(1,dt*9);b.x+=(cl(b.x,scr.l+34,scr.r-34)-b.x)*Math.min(1,dt*9);if(b.left<0)leap(b,ph.l-60-R()*200,floorY);return}
 b.size+=(1-b.size)*Math.min(1,dt*7);
 if(!b.on){b.vy+=G*dt;const y0=b.y;b.x+=b.vx*dt;b.y+=b.vy*dt;if(b.x<26||b.x>W-26){b.x=cl(b.x,26,W-26);b.vx*=-.6}if(b.y<70&&b.vy<0)b.vy*=.8;
  if(b.user&&Math.hypot(b.vx,b.vy)>420&&b.x>scr.l+14&&b.x<scr.r-14&&b.y-34>scr.t&&b.y-34<scr.b){knock(b.vx/1500);b.lie=(R()-.5)*1.1;puff(b.x,b.y-36,8,['#ffffff','#c9d2ea'],160,260);b.user=0;b.f=Math.floor(b.f);set(b,'splat',1.45);return}
  if(b.vy>0)for(const p of tops)if((p.n!=='strip'||b.user||b.perch)&&(p.n!=='floor'||!b.through)&&y0<=p.y+1&&b.y>=p.y&&b.x>p.l-10&&b.x<p.r+10){land(b,p,b.vy);break}if(!b.on&&b.y>floorY&&!b.through&&(!film||y0<=floorY+1))land(b,tops[0],b.vy);if(!b.on&&film&&b.y>=film.t){b.x=cl(b.x,film.l+30,film.r-30);land(b,tops[3],b.vy)}
  b.rot+=(cl(b.vx/1500,-.5,.5)-b.rot)*Math.min(1,dt*8);if(b.spin){b.turn=(b.turn||0)+dt*13;if(b.on||b.turn>6.28)b.spin=b.turn=0}return}
 b.turn=b.spin=0;b.y=b.on.y;
 if(b.st==='slide'){b.vx*=Math.exp(-dt*5);b.x=cl(b.x+b.vx*dt,26,W-26);lean=b.vx/900;if(b.x<b.on.l-10||b.x>b.on.r+10){b.on=null;set(b,'air',9);return}if(b.left<0){b.vx=0;set(b,'idle',b.dizzy||.6)}}
 else if(b.st==='walk'){const d=b.to-b.x;b.dir=d<0?-1:1;b.x+=b.dir*Math.min(Math.abs(d),b.speed*dt);lean=b.dir*Math.min(.16,b.speed/800);
  /* do not walk through each other */for(const o of b.id===HOME?[]:near(b,40))if((o.x-b.x)*b.dir>0&&o.st!=='walk'){if(R()<dt*1.5){b.after=0;set(b,'idle',2+R()*3)}break}
  if(b.st==='walk'&&(Math.abs(d)<2||b.left<0)){const a=b.after;b.after=0;if(a==='chase'){fly.on&&!fly.bye?set(b,'idle',.15+R()*.5):set(b,'idle',2)}else if(a==='climb'){b.on=null;b.dir=b.x<midX()?1:-1;b.hx=b.x;set(b,'climb',1e9)}else if(a==='push'){b.dir=b.x<midX()?1:-1;set(b,'push',1.8+R())}else if(a==='peek'){b.dir=b.x<midX()?-1:1;set(b,'peek',2.5+R()*3)}else if(a==='watch'){b.dir=midX()<b.x?-1:1;set(b,'watch',9+R()*12)}else if(a==='five'&&b.mate&&b.mate.on===b.on&&Math.abs(b.mate.x-b.x)<70){const o=b.mate;b.dir=o.x>b.x?1:-1;o.dir=-b.dir;puff((b.x+o.x)/2,b.y-46,5,['#ffd23f','#ffffff','#f97316'],90,90);hop(b,150);hop(o,150)}else set(b,'idle',.5+R()*2)}}
 else if(b.st==='push'){lean=b.dir*(.2+Math.sin(b.f*1.2)*.07);b.squash=Math.max(b.squash,.05);tilt.v+=b.dir*(.9+Math.sin(b.f*1.2)*1.1)*dt;if(b.left<0)set(b,'idle',3+R()*3)}
 else if(b.st==='peek'){b.x=(b.dir<0?ph.l:ph.r)+b.dir*(-16+22*Math.max(0,Math.sin(b.left*2.1)));if(b.left<0)decide(b)}
 else if(b.st==='watch'){if(b.left<0)decide(b)}
 else if(b.st==='habit'){lean=play(b,dt);if(b.left<0){if(b.want==='nap'){b.want=0;b.side=b.id==='pacing'?-b.dir:b.id==='fan'?b.dir:R()<.5?-1:1;set(b,'nap',22+R()*18)}else set(b,'idle',(2+R()*6)/pep(b))}}
 else if(b.st==='nap'){/* on its side, breathing slowly; at the end it gets up and stretches */lean=b.side*1.42;b.sq=Math.sin(b.f*.62)*.03;b.down=1;if(b.left<0){b.down=0;b.habit='stretch';b.h0=TIME.stretch;b.did=0;set(b,'habit',b.h0)}}
 else if(b.left<0)decide(b);
 else if(b.st==='idle'&&b.on.n!=='phone'&&!(b.id===CHASER&&fly.on))b.dir=midX()<b.x?-1:1;
 /* bots that stand in the same place shuffle apart */if(b.st!=='walk')for(const o of near(b,34))b.x=cl(b.x+(b.x<o.x||(b.x===o.x&&bots.indexOf(b)<bots.indexOf(o))?-1:1)*26*dt,b.on.l+8,b.on.r-8);
 b.low=(b.low||0)+((b.down||0)-(b.low||0))*Math.min(1,dt*5);b.startle=Math.max(0,(b.startle||0)-dt);b.rot+=((b.dizzy?Math.sin(b.f)*.12:lean)-b.rot)*Math.min(1,dt*(b.st==='nap'?3.2:b.habit==='roll'?14:9))}
/* where the eyes go: a big face for a reason, else at the video; only the joker looks after his butterfly. Never at the cursor */
function face(b){if(b.st!=='held'&&now()<partyEnd)return'happy';if(b.st==='nap')return'sleep';if(b.st==='held'||b.startle>0||(b.st==='air'&&b.user)||b.dizzy>1.2)return'wide';if(b.st==='habit'){if(b.face!==undefined)return b.face;if(FACE[b.habit]!==undefined)return FACE[b.habit]}
 if(b.st==='push')return'';/* by default the video */const q=b.id===CHASER&&fly.on?[fly.x,fly.y]:b.on&&b.on.n==='film'?[b.x-10,b.y+200]:[midX(),(scr.t+scr.b)/2+60];if(b.on&&(b.on.n==='phone'||b.on.n==='film')&&q[1]>b.y)return'down';
 const dx=(q[0]-b.x)*b.dir,dy=q[1]-(b.y-46);return dy<-Math.abs(dx)*.9?'up':dx<-24?'left':dx>24?'right':''}
/* a butterfly that comes by now and then and rests on a head */
const fly={on:0,x:0,y:0,t:0,next:14,host:null};
function butterfly(dt){if(still)return;const T=now();if(!fly.on){if(T>fly.next){fly.on=1;fly.t=0;fly.x=R()<.5?-20:W+20;fly.y=floorY-190-R()*120;fly.vx=fly.vy=0;fly.host=null;fly.bye=0}return}fly.t+=dt;
 if(!fly.host&&!fly.bye&&fly.t>11){const c=bots.find(b=>b.id===CHASER);if(free(c)&&c.on.n==='floor')fly.host=c}if(fly.host&&(!fly.host.on||fly.host.st==='held'||fly.sit&&fly.host.st==='walk'||fly.host.habit==='roll'&&fly.host.st==='habit')){fly.host=null;fly.bye=1;fly.sit=0}
 const h=fly.host,tx=h?h.x+(h.low?h.side*18:3):fly.bye?W/2+(fly.x<W/2?-1:1)*W:W*.36+Math.min(260,W*.22)*Math.sin(fly.t*.42),ty=h?h.y-(h.low?30:['casual','newbie','laugh','impatient'].includes(h.id)?88:67)*K:floorY-128+Math.sin(fly.t*1.9)*34,d=Math.hypot(tx-fly.x,ty-fly.y);
 if(h&&d<5){fly.sit=(fly.sit||0)+dt;fly.x=tx;fly.y=ty;if(fly.sit>5+h.x%3){fly.host=null;fly.bye=1;fly.sit=0}}else{const v=h||fly.bye?95:70;fly.vx+=((tx-fly.x)/Math.max(d,1)*v-fly.vx)*dt*1.8;fly.vy+=((ty-fly.y)/Math.max(d,1)*v+Math.sin(fly.t*8)*46-fly.vy)*dt*2.4;if(h&&d<26){fly.x+=(tx-fly.x)*dt*4;fly.y+=(ty-fly.y)*dt*4}else{fly.x+=fly.vx*dt;fly.y+=fly.vy*dt}}
 if(fly.x<-40||fly.x>W+40){fly.on=0;fly.next=T+22+R()*30}
 const k=Math.abs(Math.cos(fly.t*(fly.sit?2.4:15)))*.85+.15;g.save();g.translate(fly.x,fly.y);g.rotate(fly.sit?0:cl(fly.vx/300,-.4,.4));for(const q of[-1,1]){g.fillStyle='#f97316';g.beginPath();g.ellipse(q*4.6*k,-2.6,4.6*k,4.4,q*.5,0,7);g.fill();g.fillStyle='#ffc533';g.beginPath();g.ellipse(q*3.6*k,2.6,3.3*k,3.1,-q*.4,0,7);g.fill()}g.strokeStyle='#1a2238';g.lineWidth=1.6;g.lineCap='round';g.beginPath();g.moveTo(0,-3.6);g.lineTo(0,4);g.stroke();g.restore()}
function draw(b){const z=Z*b.size,under=b.on||tops.filter(p=>p.y>=b.y-2&&b.x>p.l&&b.x<p.r).sort((p,q)=>p.y-q.y)[0]||tops[0];
 if(!['inside','splat','climb'].includes(b.st)&&!b.behind){const high=cl((under.y-b.y)/260,0,1);g.fillStyle=`rgba(8,13,28,${.34*(1-high*.75)})`;g.beginPath();g.ellipse(b.x+1,under.y-1,(8.5+high*7+(b.low||0)*9)*b.size,1.7,0,0,7);g.fill()}
 g.save();if(b.behind){g.beginPath();g.rect(0,0,W,H);g.roundRect(ph.l,ph.t,ph.r-ph.l,ph.b-ph.t,46);g.clip('evenodd')}if(b.on&&b.on.n==='phone'){const h=ph.b-ph.t;g.translate(Math.sin(tilt.a)*h,(b.x-midX())*Math.sin(tilt.a))}g.translate(b.x,b.y-26*z+(b.low||0)*9.5*z);g.rotate(b.rot+(b.turn||0));g.translate(0,26*z-(b.lift||0));const q=b.squash+(b.sq||0);g.scale(b.dir*z*(1+q),z*(1-q));
 /* the picture without its own shadow */g.drawImage(sprite(b.id,((Math.floor(b.f)%FRAMES)+FRAMES)%FRAMES,face(b)),0,0,UW*RES,(HEAD+GY-4)*RES,-CX,-(HEAD+GY),UW,HEAD+GY-4);g.restore();if(b.card){g.save();g.translate(b.x-b.dir*3,b.y-66*K-b.card*18);g.rotate(.12);g.scale(b.card,b.card);g.fillStyle='#ff2d4a';g.beginPath();g.roundRect(-8,-11,16,22,2.5);g.fill();g.fillStyle='rgba(255,255,255,.35)';g.beginPath();g.roundRect(-5,-8,3.5,11,1.5);g.fill();g.restore()}if(b.balls)for(const[x,y,c]of b.balls){g.globalAlpha=b.ballA;g.fillStyle=c;g.beginPath();g.arc(b.x+x,b.y+y,4,0,7);g.fill();g.globalAlpha=1}
 if(b.dizzy>0&&b.on)for(let i=0;i<3;i++){const a=b.f*.55+i*2.09;g.fillStyle='#ffc533';g.beginPath();g.arc(b.x+Math.cos(a)*22,b.y-68*K+Math.sin(a)*6,2.6,0,7);g.fill()}
 if(b.st==='nap'&&b.low>.8)for(let i=0;i<2;i++){const u=(b.f*.09+i*.5)%1;g.globalAlpha=1-u;g.fillStyle='#5b6478';g.font=`600 ${9+u*8}px system-ui`;g.fillText('z',b.x+b.side*(20+u*12),b.y-34-u*30)}g.globalAlpha=1}
/* ---- picking them up ---- */
const mouse={x:0,y:0,log:[]};let held=null,down=0;const hit=(x,y)=>[...bots].reverse().find(b=>Math.abs(x-b.x)<30*K*b.size&&y>b.y-(['casual','newbie','laugh'].includes(b.id)?84:66)*K*b.size&&y<b.y+4);
addEventListener('pointermove',e=>{mouse.x=e.pageX;mouse.y=e.pageY;const n=performance.now();mouse.log.push([n,e.pageX,e.pageY]);while(mouse.log.length&&n-mouse.log[0][0]>90)mouse.log.shift();if(!held)document.body.classList.toggle('over',!!hit(e.pageX,e.pageY))});
addEventListener('pointerdown',e=>{const b=hit(e.pageX,e.pageY);if(!b)return;e.preventDefault();mouse.x=e.pageX;mouse.y=e.pageY;mouse.log=[[performance.now(),e.pageX,e.pageY]];held=b;down=performance.now();b.sx=e.pageX;b.sy=e.pageY;b.gx=e.pageX-b.x;b.gy=e.pageY-b.y;b.on=null;b.after=b.want=0;b.dizzy=0;b.sway=0;b.user=1;b.perch=0;b.behind=0;set(b,'held',1e9);bots.push(bots.splice(bots.indexOf(b),1)[0]);document.body.classList.add('held')});
/* a finger on a bot moves the bot, not the page */addEventListener('touchstart',e=>{if(hit(e.touches[0].pageX,e.touches[0].pageY))e.preventDefault()},{passive:false});
function drop(e){if(!held)return;const b=held;held=null;document.body.classList.remove('held');const tap=performance.now()-down<260&&Math.hypot(mouse.x-b.sx,mouse.y-b.sy)<8,l=mouse.log,a=l[0],z=l[l.length-1],s=a&&z&&z[0]>a[0]?1000/(z[0]-a[0]):0,late=performance.now()-(z?z[0]:0)>90;
 /* a throw keeps less than half of the hand's speed, and a slow or short movement is no throw at all: the bot is just let go */const gentle=late||tap||Math.hypot(mouse.x-b.sx,mouse.y-b.sy)<50||Math.hypot((z[1]-a[1])*s,(z[2]-a[2])*s)<550;b.vx=gentle?0:cl((z[1]-a[1])*s*.42,-620,620);b.vy=gentle?0:cl((z[2]-a[2])*s*.42,-720,500);
 if(tap){b.on=tops.find(p=>Math.abs(p.y-b.y)<14&&b.x>p.l-10&&b.x<p.r+10)||tops[0];b.y=Math.min(b.y,b.on.y);trick(b);return}
 if(Math.hypot(b.vx,b.vy)<260&&b.x>scr.l&&b.x<scr.r&&b.y-30>scr.t&&b.y-30<scr.b){b.rot=0;set(b,'inside',5);return}set(b,'air',9)}
addEventListener('pointerup',drop);addEventListener('pointercancel',drop);
/* ---- go ---- */
let last=0,seenOnce=0;function frame(now){if(seenOnce&&scrollY>rest){/* scrolled past: rest */if(!video.paused)video.pause();last=now;requestAnimationFrame(frame);return}if(!still&&seenOnce&&video.paused)video.play().catch(()=>{});seenOnce=1;const dt=Math.min(.033,(now-last)/1000||0);last=now;g.clearRect(0,0,W,H);phone(dt);spells();for(const b of bots){step(b,dt)}for(const b of bots)draw(b);for(let i=bits.length-1;i>=0;i--){const p=bits[i];p.t+=dt;if(p.t>p.life){bits.splice(i,1);continue}p.vy+=(p.g||900)*dt;p.x+=p.vx*dt;p.y+=p.vy*dt;if(p.floor&&p.y>p.floor){p.y=p.floor;p.vy*=-.4;p.vx*=.75}g.globalAlpha=p.solid?Math.min(1,(1-p.t/p.life)*6):1-p.t/p.life;g.fillStyle=p.c;if(p.note){g.font=`600 ${p.s}px system-ui`;g.fillText(p.note,p.x+Math.sin(p.t*5)*3,p.y)}else{g.beginPath();g.arc(p.x,p.y,p.s/2,0,7);g.fill()}}g.globalAlpha=1;butterfly(dt);if(video.duration)$('.ph-bar').style.width=video.currentTime/video.duration*100+'%';if(!still)requestAnimationFrame(frame)}
function place(){measure();bots.forEach(b=>{if(b.on)b.on=tops.find(p=>p.n===b.on.n);b.x=cl(b.x,26,W-26)})}
const start=()=>{measure();if(!film)bots.splice(bots.findIndex(b=>b.id===DIRECTOR),1);if(W<760)for(const id of['fan','impatient','pacing','newbie'])bots.splice(bots.findIndex(b=>b.id===id),1);/* two sit on the phone from the start, the others stand around it */const l=Math.max(40,W/2-430),u=Math.min(1,(W-60)/860),px=(ph.l+ph.r)/2,at={newbie:[strip.r-32,2],laugh:[l+215*u],impatient:[cl(ph.l-46,26,W-26)],pacing:[cl(ph.r+44,40,W-30)],casual:[cl(ph.l-150,26,W-26)],referee:[px-40,1],fan:[px+48,1],ending:film?[home(),3]:0};bots.forEach(b=>{const[x,up]=at[b.id];b.on=tops[up||0];b.perch=up===2;b.y=b.on.y;b.x=x;b.dir=up?(b.id==='fan'?-1:1):b.x<px?1:-1;set(b,'idle',(b.id==='fan'?1:3)+R()*7);if(b.id===SLEEPER){b.side=-1;b.low=1;b.down=1;b.rot=-1.42;set(b,'nap',14+R()*8)}});if(still)video.pause();frame(performance.now());
/* the other pictures of the bots are drawn while the browser has nothing to do, so no movement stutters the first time */let n=0;const idle=window.requestIdleCallback||(f=>setTimeout(()=>f({timeRemaining:()=>6}),60)),warm=d=>{while(n<bots.length*FRAMES&&d.timeRemaining()>5){sprite(bots[Math.floor(n/FRAMES)].id,n%FRAMES);n++}if(n<bots.length*FRAMES)idle(warm)};if(!still)idle(warm)};start();addEventListener('load',place);addEventListener('resize',place);};
/* The row at the end of the page: the same bots, but each one belongs to its place. It can be picked up and springs back; a click gets its own
   reaction; when the address is copied down there they all jump. The pictures in the page (.bye .bot) only keep the places, and are what is left without this script. */
function crew(){const bye=document.querySelector('.bye'),spots=[...document.querySelectorAll('.bye .bot')];if(!bye||!spots.length||matchMedia('(prefers-reduced-motion: reduce)').matches)return;
const UP=150,R=Math.random,cv=document.createElement('canvas'),g=cv.getContext('2d'),bits=[],COLS=['#f97316','#ffc533','#8fa3ea','#46c78c','#ff5d7a'];cv.className='crew';cv.setAttribute('aria-hidden','true');bye.prepend(cv);bye.classList.add('alive');
const all=spots.map((e,i)=>({e,id:[...e.classList].find(c=>c.startsWith('b-')).slice(2),x:0,y:0,vx:0,vy:0,jump:0,vj:0,rot:0,f:R()*18,beat:i*.37,happy:0,spin:0,big:0,shake:0}));let W=0,H=0,z=1,seen=false,held=null,sx=0,sy=0,t0=0,over=null,mx=-1e4,my=0,last=0,party=0;
/* where everybody stands, measured without the fading and shrinking of the section */
const measure=()=>{W=bye.offsetWidth;const row=all[0].e.parentNode;H=row.offsetTop+row.offsetHeight+UP+16;const d=Math.min(2,devicePixelRatio||1);cv.width=W*d;cv.height=H*d;cv.style.height=H+'px';g.setTransform(d,0,0,d,0,0);for(const b of all){z=b.e.offsetWidth/UW;b.hx=b.e.offsetLeft+CX*z+z;b.hy=UP+b.e.offsetTop+(HEAD+GY)*z}};
const at=e=>{const r=cv.getBoundingClientRect(),k=r.width/W||1;return[(e.clientX-r.left)/k,(e.clientY-r.top)/k]},hit=(x,y)=>all.find(b=>Math.abs(x-b.hx-b.x)<22*z&&y>b.hy+b.y-58*z&&y<b.hy+b.y+6);
const puff=(b,n,cols,up=330,note)=>{for(let i=0;i<n;i++)bits.push({x:b.hx+b.x+(R()-.5)*16,y:b.hy+b.y-b.jump-52*z,vx:(R()-.5)*260,vy:-up*(.4+R()*.8),c:cols[Math.floor(R()*cols.length)],s:note?13+R()*7:3+R()*4,t:0,life:.8+R()*.6,note})},jump=(b,v)=>{if(b!==held&&b.jump<2)b.vj=v*Math.sqrt(z)};
/* a click: everyone has something of their own */
const TRICK={casual:b=>puff(b,20,['#fff0b0','#ffe07a','#ffd23f']),laugh:b=>puff(b,26,COLS,400),fan:b=>puff(b,6,['#ff3d5a','#ff7a90'],230,'\u2665'),newbie:b=>{b.spin=1},impatient:b=>{b.shake=.7},gamer:b=>{puff(b,14,['#ff4f7a','#ffd23f','#6fe0ff']);setTimeout(()=>jump(b,260),520)},doubter:b=>{b.big=1}};
function frame(now){if(!seen)return;const dt=Math.min(.033,(now-last)/1000||0);last=now;g.clearRect(0,0,W,H);const T=now/1000;
 for(const b of all){b.f+=dt*(b===held?20:10.5);b.happy=Math.max(0,b.happy-dt);b.shake=Math.max(0,b.shake-dt);b.big=Math.max(0,b.big-dt*1.1);if(b.spin){b.spin-=dt*1.9;if(b.spin<=0)b.spin=0}
  if(b===held){const k=1-Math.exp(-dt*20),ox=b.x;b.x+=(mx-sx-b.x)*k;b.y+=(my-sy-b.y)*k;b.rot+=(Math.max(-.5,Math.min(.5,(b.x-ox)*.03))-b.rot)*Math.min(1,dt*12)}
  else{/* a spring brings it home, with a little overshoot */b.vx+=(-b.x*190-b.vx*17)*dt;b.vy+=(-b.y*190-b.vy*17)*dt;b.x+=b.vx*dt;b.y+=b.vy*dt;b.rot+=(Math.max(-.3,Math.min(.3,b.vx/2600))-b.rot)*Math.min(1,dt*10);
   b.vj-=1500*dt;b.jump+=b.vj*dt;if(b.jump<=0){b.jump=0;b.vj=0;b.beat+=dt;/* now and then a small hop */if(b.beat>2.6){b.beat=-R()*2;jump(b,150+R()*50)}}}
  const x=b.hx+b.x+(b.shake?Math.sin(T*55)*4*b.shake:0),y=b.hy+b.y-b.jump,far=Math.min(1,Math.hypot(b.x,b.y)/90),q=z*(1+.28*Math.sin(Math.PI*b.big));
  g.fillStyle=`rgba(8,13,28,${.34*(1-.7*Math.min(1,b.jump/70))*(1-far)})`;g.beginPath();g.ellipse(b.hx+b.x,b.hy-1,8*z,1.6*z,0,0,7);g.fill();
  const face=b===held?'wide':b.happy||T<party?'happy':'';
  g.save();g.translate(x,y-26*q);g.rotate(b.rot+(b.spin?(1-b.spin)*Math.PI*2:0));g.translate(0,26*q);g.scale(q,q);g.drawImage(sprite(b.id,((Math.floor(b.f)%FRAMES)+FRAMES)%FRAMES,face),0,0,UW*RES,(HEAD+GY-4)*RES,-CX,-(HEAD+GY),UW,HEAD+GY-4);g.restore()}
 for(let i=bits.length-1;i>=0;i--){const p=bits[i];p.t+=dt;if(p.t>p.life){bits.splice(i,1);continue}p.vy+=(p.note?220:800)*dt;p.x+=p.vx*dt;p.y+=p.vy*dt;g.globalAlpha=1-p.t/p.life;g.fillStyle=p.c;if(p.note){g.font=`600 ${p.s}px system-ui`;g.fillText(p.note,p.x,p.y)}else{g.beginPath();g.arc(p.x,p.y,p.s/2,0,7);g.fill()}}g.globalAlpha=1;requestAnimationFrame(frame)}
addEventListener('pointermove',e=>{if(!seen)return;[mx,my]=at(e);if(!held){over=hit(mx,my);document.body.classList.toggle('over-crew',!!over)}});
addEventListener('pointerdown',e=>{if(!seen)return;[mx,my]=at(e);const b=hit(mx,my);if(!b)return;e.preventDefault();held=b;b.y-=b.jump;b.jump=b.vj=b.vx=b.vy=0;sx=mx-b.x;sy=my-b.y;t0=performance.now();b.px=mx;b.py=my;document.body.classList.add('held')});
addEventListener('touchstart',e=>{if(seen&&hit(...at(e.touches[0])))e.preventDefault()},{passive:false});
const drop=()=>{if(!held)return;const b=held;held=null;document.body.classList.remove('held');if(performance.now()-t0<300&&Math.hypot(mx-b.px,my-b.py)<10){b.happy=1.3;jump(b,330);TRICK[b.id]&&TRICK[b.id](b)}};addEventListener('pointerup',drop);addEventListener('pointercancel',drop);
bye.addEventListener('copied',()=>{if(!seen)return;party=performance.now()/1000+2.4;all.forEach((b,i)=>{for(let k=0;k<3;k++)setTimeout(()=>{jump(b,[340,280,320][k]+R()*50);if(k!==1)puff(b,13,COLS,380)},i*60+k*620)})});
measure();addEventListener('load',measure);addEventListener('resize',measure);document.fonts.ready.then(measure);
new IntersectionObserver(([e])=>{const was=seen;seen=e.isIntersecting;if(seen&&!was){measure();last=performance.now();requestAnimationFrame(frame)}},{rootMargin:'80px'}).observe(cv)}
/* Everything arrives together. This script runs in the head, before anything is painted: it hides the page, waits for the text and the first
   picture of the video, puts the bots in their places and shows it all at once. Whatever goes wrong, the page shows after 1.2 seconds. */
(()=>{const root=document.documentElement,show=()=>root.classList.remove('arriving');root.classList.add('arriving');setTimeout(show,1200);
const go=()=>{const im=new Image(),src=document.querySelector('.phone video')?.poster;let done=0;const once=()=>{if(done++)return;try{living();crew()}finally{show()}};if(!src)return once();/* the first picture and the font, or 0.7 seconds */const pic=new Promise(r=>{im.onload=im.onerror=r;im.src=src});Promise.all([pic,document.fonts.load('700 40px "Plus Jakarta Sans"').catch(()=>0)]).then(once);setTimeout(once,700)};
document.readyState==='loading'?addEventListener('DOMContentLoaded',go):go()})();
