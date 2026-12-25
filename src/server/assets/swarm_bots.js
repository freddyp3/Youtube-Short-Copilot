/* The swarm's bots, drawn in code. Everyone is the same hover bot; one oversized thing says who it is.
   Viewers are pale blue, critics are yellow with a bow tie and half-shut eyes. The look is a mix: bodies and items are layers of
   cut paper, the face and the outline are chalk lines that wobble a little. A sprite is a UW x UH box (ground at
   HEAD + GY, body centre near CX), drawn with RES pixels per unit. */
const UW=80,UH=76,HEAD=18,GY=44,CX=30,RES=3,FRAMES=18,BEAT=FRAMES*7/12;
/* id: [name, item, critic?, hat height above the ground] */
const CAST={impatient:['Impatient','dangle',0,46],newbie:['New viewer','question',0,56],gamer:['Gamer','pad',0,39],casual:['Casual','popcorn',0,54],laugh:['Giggler','jester',0,53],doubter:['Doubter','lens',0,39],fan:['Fan','foam',0,39],
 hook:['Hook critic','rod',1,46],pacing:['Pacing critic','watch',1,39],ending:['Ending critic','clap',1,39],sound:['Sound critic','phones',1,46],community:['Community critic','mega',1,39],referee:['Referee','card',1,39]};
const S=Math.sin,ITEMS={
dangle:{at:a=>[a.hx,a.top],icon:[8,-6,20,13],art(p,t){const w=S(t*2)*1.4;p.line([[-5,1],[5,1]],'#ff5d5d',2.4);p.line([[0,0],[2,-6],[15,-5]],'#c9905a',1.6);p.line([[15,-5],[15+w,2]],'#ffffff',.8);p.box(10.5+w,1,9,12,'#39415f',2);p.box(12+w,2.8,6,8,'#6fe0ff',1);p.poly([[13.8+w,4.6],[13.8+w,9],[17+w,6.8]],'#ff3b5c')}},
question:{at:a=>[a.hx,a.top],icon:[-9,-19,9,3],art(p,t){const w=S(t*2)*.8;p.ell(0,1,8,2.4,'#2f9e6e');p.box(-5,-3.5,10,4.5,'#46c78c',2);p.line([[-4+w,-13],[-3+w,-16.5],[1+w,-18],[4.6+w,-16],[4.6+w,-13],[1+w,-10.6],[.8+w,-8.6]],'#ffd93b',3);p.ell(.8+w,-5,1.7,1.6,'#ffd93b')}},
popcorn:{at:a=>[a.hx,a.top+1],icon:[-9,-16,9,2],art(p,t){const f=(t/6.283)%1;p.ell(-9-f*4,-9+f*14,1.6,1.5,'#fff0b0');p.ell(-5,-12,3.6,3.2,'#fff0b0');p.ell(0,-13.5,4,3.4,'#ffe07a');p.ell(5,-12,3.6,3.2,'#fff0b0');p.poly([[-8,-11],[8,-11],[6,1],[-6,1]],'#ffffff');p.poly([[-8,-11],[-4.6,-11],[-3.6,1],[-6,1]],'#f0364f');p.poly([[-1.6,-11],[1.8,-11],[1.4,1],[-1.2,1]],'#f0364f');p.poly([[5,-11],[8,-11],[6,1],[3.8,1]],'#f0364f')}},
lens:{at:a=>[a.lx??a.ex+4.5,a.ey],icon:[-8,-8,8,15],front:1,art(p){p.line([[1,7],[3,14]],'#8d5a34',3.2);p.ell(0,0,8.2,8.2,'#2b6fe0');p.ell(0,0,6.4,6.4,'#ffffff');p.ell(1.4,.4,3.4,3.6,'#17121f');p.ell(2.4,-1,1.2,1.2,'#ffffff')}},
foam:{at:a=>a.lh||[a.hand[0]+1,a.hand[1]],icon:[-7,-19,8,3],art(p,t){p.g.save();p.g.rotate(-.03+S(t*2)*.06);p.box(-3,-19,5.4,12,'#ff7a1a',2.6);p.box(-6.4,-10.5,12.4,12.5,'#ff7a1a',3.4);p.ell(5.6,-4.4,1.9,3.2,'#ff7a1a',.3);p.line([[-1.6,-6.6],[.2,-8],[.2,-2]],'#ffffff',1.7);p.g.restore()}},
pad:{at:a=>a.pad||[a.hx+2,a.ey+12],front:1,icon:[-11,-6,11,8],art(p,t){p.ell(-7.4,2.4,3.4,4.8,'#3f4a78',.35);p.ell(7.4,2.4,3.4,4.8,'#3f4a78',-.35);p.box(-9.6,-5,19.2,8.6,'#3f4a78',3.4);p.box(-7.4,-2,5,1.7,'#ffffff');p.box(-5.8,-3.6,1.7,5,'#ffffff');p.ell(6.4,-2.6,1.3,1.3,'#ff4f7a');p.ell(3.8,.2,1.3,1.3,'#ffd23f')}},
jester:{at:a=>[a.hx,a.top+1],icon:[-15,-15,15,4],art(p,t){const w=S(t*2)*1.2;p.path(g=>{g.moveTo(-8,0);g.quadraticCurveTo(-8,-12,-13,-4+w);g.quadraticCurveTo(-13,-15,-4,-13);g.quadraticCurveTo(1,-11,1,0);g.closePath()},'#4c7dff');p.path(g=>{g.moveTo(8,0);g.quadraticCurveTo(8,-12,13,-4-w);g.quadraticCurveTo(13,-15,4,-13);g.quadraticCurveTo(-1,-11,-1,0);g.closePath()},'#e5384f');p.box(-9,-2,18,4,'#ffd23f',1.6);p.ell(-13,-2.6+w,2.2,2.2,'#ffd23f');p.ell(13,-2.6-w,2.2,2.2,'#ffd23f')}},
rod:{at:a=>[a.hand[0],a.hand[1]],hand:1,icon:[-2,-17,19,6],art(p,t){const w=S(t*2)*1.3;p.line([[-2,4],[13,-16]],'#b9753c',2);p.ell(1,0,2.4,2.4,'#e8e4f2');p.line([[13,-16],[15+w,-7]],'#ffffff',.8);p.ell(15+w,-2.5,3,4.6,'#ff6a8a');p.poly([[15+w,1],[12+w,5.5],[18+w,5.5]],'#ff6a8a');p.ell(16+w,-4.4,1,1,'#17121f')}},
watch:{at:a=>[a.hand[0]+3,a.hand[1]],hand:1,icon:[-9,-12,9,9],art(p,t){p.box(-1.8,-12,3.6,4,'#e8a200',1);p.line([[6,-7],[8,-9]],'#e8a200',2);p.ell(0,0,8.6,8.6,'#e23b4e');p.ell(0,0,6.6,6.6,'#ffffff');p.line([[0,0],[S(t)*4.6,-Math.cos(t)*4.6]],'#17121f',1.6);p.ell(0,0,1.2,1.2,'#17121f')}},
clap:{at:a=>[a.hand[0]+4,a.hand[1]],hand:1,icon:[-9,-13,10,7],art(p,t){p.box(-8,-5,17,12,'#4b4a63',1);p.line([[-5,0],[6,0]],'#ffffff',1.4);p.line([[-5,3.6],[3,3.6]],'#ffffff',1.4);p.g.save();p.g.translate(-8,-5);p.g.rotate(-.12-Math.max(0,S(t*2))*.42);p.box(0,-4.4,17,4.2,'#ffffff');p.poly([[2,-4.4],[5,-4.4],[3,-.2],[0,-.2]],'#4b4a63');p.poly([[8,-4.4],[11,-4.4],[9,-.2],[6,-.2]],'#4b4a63');p.poly([[14,-4.4],[17,-4.4],[15,-.2],[12,-.2]],'#4b4a63');p.g.restore()}},
phones:{at:a=>[a.phx??a.hx-1,a.phy??a.ey],front:1,icon:[-13,-14,8,7],art(p,t){p.line([[-9,0],[-9.5,-9],[-3,-12.6],[4,-11]],'#ff4fa0',2.6);p.box(-13,-5.6,8,12,'#ff4fa0',3.2);p.box(-11.4,-2.8,3,6.4,'#ffc0dd',1.4);const w=S(t*2);p.ell(-16,-11+w,1.8,1.5,'#6ff0d0');p.line([[-14.5,-11+w],[-14.5,-16+w],[-11.6,-15+w]],'#6ff0d0',1.3)}},
mega:{at:a=>[a.mx??a.hx+9,a.my??a.ey+6],front:1,icon:[-4,-8,15,9],art(p,t){p.box(-4,-2.4,5,5,'#ffffff',1);p.box(-1.6,2,3,5,'#8d2f3f',1);p.poly([[0,-2.4],[9,-7.5],[9,7.5],[0,2.4]],'#ff5148');p.ell(9,0,2.2,7.6,'#ffffff');if(S(t*2)>-.2){p.line([[13,-4],[15.4,-6]],'#ffd93b',1.5);p.line([[13.6,0],[16.6,0]],'#ffd93b',1.5);p.line([[13,4],[15.4,6]],'#ffd93b',1.5)}}},
card:{at:a=>[a.hand[0]+1,a.hand[1]-2],hand:1,icon:[-5,-13,6,3],art(p,t){p.g.save();p.g.rotate(.14+S(t*2)*.08);p.box(-4,-12,9,13,'#ff2d4a',1.4);p.box(-2.4,-10.4,2,6,'#ff8fa0',1);p.g.restore()}}};
/* ---- paper and chalk ---- */
const CHALK='#ffffff',canvas=(w,h)=>{const k=document.createElement('canvas');k.width=w;k.height=h;return k},layer=()=>{const k=canvas(UW*RES,UH*RES),g=k.getContext('2d');g.setTransform(RES,0,0,RES,(CX-20)*RES,HEAD*RES);return[k,g]};
/* the pen the bodies and ITEMS are drawn with: every shape goes through paint(path, colour), every line through stroke(path, colour, width) */
function pen(g,paint,stroke){const o={g},run=(P,p)=>p.forEach((q,i)=>i?P.lineTo(q[0],q[1]):P.moveTo(q[0],q[1]));
 o.ell=(x,y,a,b,c,r=0)=>{const P=new Path2D;P.ellipse(x,y,Math.abs(a),Math.abs(b),r,0,7);paint(g,P,c)};
 o.box=(x,y,w,h,c,r=0)=>{const P=new Path2D;P.roundRect(x,y,w,h,r);paint(g,P,c)};
 o.poly=(p,c)=>{const P=new Path2D;run(P,p);P.closePath();paint(g,P,c)};
 o.line=(p,c,w=1.5)=>{const P=new Path2D;run(P,p);g.lineCap=g.lineJoin='round';stroke(g,P,c,w)};
 o.path=(f,c)=>{const P=new Path2D;f(P);paint(g,P,c)};return o}
const flat=(g,P,c)=>{g.fillStyle=c;g.fill(P)},line=(g,P,c,w)=>{g.strokeStyle=c;g.lineWidth=w;g.stroke(P)},lift=(g,a,b,y)=>{g.shadowColor=`rgba(8,13,32,${a})`;g.shadowBlur=b*RES;g.shadowOffsetY=y*RES};
const paper=(g,P,c)=>{g.save();lift(g,.55,1.3,.9);flat(g,P,c);g.restore();g.save();g.clip(P);line(g,P,'rgba(255,255,255,.4)',.6);g.restore()},strip=(g,P,c,w)=>{g.save();lift(g,.5,1,.6);line(g,P,c,w);g.restore()};
/* a chalk line hides the chalk behind it, so shapes in front stay in front */
const outline=(g,P)=>{g.save();g.globalCompositeOperation='destination-out';g.fill(P);g.restore();line(g,P,CHALK,1.05)};
/* paper fibres: the same speckle for everyone */
let fibres;function grain(k){const g=k.getContext('2d');if(!fibres){fibres=canvas(96,96);const h=fibres.getContext('2d'),im=h.createImageData(96,96);for(let i=0;i<im.data.length;i+=4){const v=Math.random();im.data.fill(v<.5?0:255,i,i+3);im.data[i+3]=v<.5?v*30:(v-.5)*40}h.putImageData(im,0,0)}g.setTransform(1,0,0,1,0,0);g.globalCompositeOperation='source-atop';g.fillStyle=g.createPattern(fibres,'repeat');g.fillRect(0,0,k.width,k.height);return k}
/* the hand-drawn wobble: every row and column shifts by a small wave */
function wobble(k,pose,a){const m=canvas(k.width,k.height),o=canvas(k.width,k.height),e=m.getContext('2d'),h=o.getContext('2d');for(let y=0;y<k.height;y++)e.drawImage(k,0,y,k.width,1,S(y/RES*.31+pose*2.1)*a*RES,y,k.width,1);for(let x=0;x<k.width;x++)h.drawImage(m,x,0,1,k.height,x,S(x/RES*.27+pose*1.7)*a*RES,1,k.height);return o}
/* ---- the hover bot ---- */
function draw(id,t,blink,mood=''){const[,it,crit]=CAST[id],item=ITEMS[it],m=crit?'#ffc533':'#b7c4ea',m2=crit?'#e09a12':'#8d9dd0',[k,g]=layer(),[q,h]=layer(),p=pen(g,paper,strip),c=pen(h,outline,(g,P,_,w)=>line(g,P,CHALK,w)),both=(f,...a)=>{p[f](...a);c[f](...a)};
 const cx=21,fl=S(t)*.6,low=33.8-S(t)*.8,top=low-28,L=cx-13.2,R=cx+13.2,ex=cx+2.2,ey=top+10.4,hy=low-8.8,a={hx:cx,top,ex,ey,hand:[R+4,hy],lh:[L-2,hy+fl],pad:[cx+1,low-4]};
 const hands=()=>{if(it==='pad'){both('ell',cx-8.5,low-2.6,2.7,2.7,m2);both('ell',cx+10.5,low-2.6,2.7,2.7,m2)}else both('ell',a.hand[0]-1,a.hand[1],2.9,2.9,m2)};
 /* items are paper only; they cut the chalk they cover */
 const art=()=>{const[x,y]=item.at(a);for(const o of[p,pen(h,(g,P)=>{g.save();g.globalCompositeOperation='destination-out';g.fill(P);g.restore()},(g,P,_,w)=>{g.save();g.globalCompositeOperation='destination-out';line(g,P,'#000',w);g.restore()})]){o.g.save();o.g.translate(x,y);item.art(o,t);o.g.restore()}};
 both('box',cx-7,low-2.4,14,4.2,m2,1.8);both('box',L,top,26.4,28,m,9.5);if(it!=='foam'&&it!=='pad')both('ell',L-2.4,hy-.8+fl*1.4,2.7,3.5,m2);both('box',L+2.8,top+3.8,20.8,13.2,'#1a2238',6.4);
 const gx=mood==='left'?-2.6:mood==='right'?2.2:0,gy=mood==='up'?-2.4:mood==='down'?2.3:0;
 if(mood==='sleep'){for(const x of[-4.6,4.6])c.line([[ex+x-2.3,ey-.6],[ex+x,ey+.9],[ex+x+2.3,ey-.6]],0,1.35);c.line([[ex-.7,ey+4],[ex+.9,ey+4]],0,1.5)}
 else if(mood==='happy'){for(const x of[-4.6,4.6])c.line([[ex+x-2.3,ey+.5],[ex+x,ey-1.9],[ex+x+2.3,ey+.5]],0,1.5);c.line([[ex-2.6,ey+2.4],[ex,ey+4.2],[ex+2.6,ey+2.4]],0,1.4)}
 else if(mood==='wide'){for(const x of[-4.6,4.6])c.ell(ex+x,ey-.9,2,2.5,0);c.ell(ex,ey+4,1.1,1.2,0)}
 else if(id==='laugh'&&!mood){for(const x of[-4.2,4.8])c.line([[ex+x-2.6,ey+.4],[ex+x,ey-2.4],[ex+x+2.6,ey+.4]],0,1.5);c.line([[ex-2.6,ey+2.4],[ex+.4,ey+5],[ex+3.4,ey+2.4],[ex-2.6,ey+2.4]],0,1.2)}
 else if(crit){c.line([[ex-6.4+gx*.6,ey+.8+gy*.6],[ex-2.2+gx*.6,ey+.8+gy*.6]],0,2);c.line([[ex+2.4+gx*.6,ey+.8+gy*.6],[ex+6.6+gx*.6,ey+.8+gy*.6]],0,2);c.line([[ex-7,ey-3.4],[ex-2.2,ey-2.2]],0,1.2)}
 else{for(const x of[-4.4,4.4])blink?c.line([[ex+x+gx-1.8,ey-.6],[ex+x+gx+1.8,ey-.6]],0,1.3):c.line([[ex+x+gx,ey-1.5+gy],[ex+x+gx,ey-.1+gy]],0,3);mood==='down'||c.line([[ex-2,ey+2.4],[ex,ey+3.6],[ex+2,ey+2.4]],0,1.2)}
 if(crit){const y=low-6;for(const d of[-1,1])p.poly([[cx+1,y],[cx+1+d*4.4,y-2.6],[cx+1+d*4.4,y+2.6]],'#1a2238');p.ell(cx+1,y,1.2,1.2,'#5b6478')}
 if(!item.front){art();hands()}else{if(it!=='pad')hands();art();if(it==='pad'||item.hand)hands()}return[grain(k),q]}
/* sprite(id, frame): frame -1 is standing still. The wobble has two poses per loop, so the lines breathe instead of shaking */
const store={};
function sprite(id,f,mood=''){if(mood&&f>=0)f=Math.floor(f/3)*3;const key=id+f+mood;if(store[key])return store[key];const t=Math.max(0,f)/FRAMES*6.2832,pose=f<FRAMES/2?0:1,[k,q]=draw(id,t,Math.floor(f*12/FRAMES)===7&&id!=='doubter',mood),o=canvas(k.width,k.height),g=o.getContext('2d');
 g.fillStyle='rgba(8,13,28,.4)';g.beginPath();g.ellipse((CX+1)*RES,(HEAD+GY)*RES,(6.5+S(t)*.5)*RES,1.1*RES,0,0,7);g.fill();g.drawImage(wobble(k,pose,.22),.5*RES,.4*RES);g.drawImage(wobble(q,pose,.34),0,0);return store[key]=o}
/* icon(id): the item alone, as the badge in the chat */
function icon(id){const n=60,b=ITEMS[CAST[id][1]].icon,k=canvas(n,n),g=k.getContext('2d'),z=(n-6)/Math.max(b[2]-b[0],b[3]-b[1]);g.translate(n/2,n/2);g.scale(z,z);g.translate(-(b[0]+b[2])/2,-(b[1]+b[3])/2);ITEMS[CAST[id][1]].art(pen(g,flat,line),.6);return k}
/* head(id): the bot from the chest up, for the chat */
function head(id){const k=canvas(84,84),g=k.getContext('2d');g.imageSmoothingQuality='high';g.drawImage(sprite(id,-1),9*RES,7*RES,44*RES,44*RES,0,0,84,84);return k}
