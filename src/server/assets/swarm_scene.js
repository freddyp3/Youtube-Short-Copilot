/* The scene on the landing page: a video player whose graph shows how many people still watch. Viewers ride it, two leave at the drop, two
   critics pull the slow part out of the video, the graph rises and everybody comes back. Drawn with the same bots as the review. */
(()=>{const SHOTS=73;
const O='#f97316',N='#1a2238',G='#c9d0dd',P=Math.PI,cl=(x,a=0,b=1)=>Math.max(a,Math.min(b,x)),ease=x=>{x=cl(x);return x*x*(3-2*x)},out=(x,k=1.9)=>{x=cl(x)-1;return 1+(k+1)*x*x*x+k*x*x},mix=(a,b,u)=>a+(b-a)*u,rn=(i,k=1)=>{const x=Math.sin(i*127.1+k*311.7)*43758.5;return x-Math.floor(x)};
const cv=document.getElementById('scene'),film=new Image(),still=matchMedia('(prefers-reduced-motion: reduce)').matches;if(!cv)return;const g=cv.getContext('2d');
const bot=(id,x,y,z=1.2,r=0,f=0,sx=1,sy=1)=>{g.save();g.translate(x,y);g.rotate(r);g.scale(sx*z,sy*z);g.drawImage(sprite(id,((Math.floor(f)%FRAMES)+FRAMES)%FRAMES),-CX,-(HEAD+GY),UW,UH);g.restore()};
const line=(p,col,w,d=[])=>{g.strokeStyle=col;g.lineWidth=w;g.lineCap=g.lineJoin='round';g.setLineDash(d);g.stroke(p);g.setLineDash([])};
const dust=(x,y,u,s=1)=>{if(u<=0||u>=1)return;for(let i=0;i<60;i++){const a=rn(i)*6.28,r=(6+rn(i,2)*34)*Math.sqrt(u)*s;g.fillStyle=['#a9bbe8','#c3cef0','#1a2238','#f97316'][i%4];g.globalAlpha=1-u;g.fillRect(x+Math.cos(a)*r,y-24+Math.sin(a)*r-u*14,3,3)}g.globalAlpha=1};
/* the background: four pictures a second, up to the last fight; it stops before the zoom at the end */
const frame=(s,x,y,w,h,r)=>{const n=Math.max(0,Math.min(SHOTS-1,Math.floor(s/20*SHOTS)));g.save();g.beginPath();g.roundRect(x,y,w,h,r);g.clip();g.drawImage(film,n%10*440,Math.floor(n/10)*238,440,238,x,y,w,h);g.restore()};
const shadow=fn=>{g.save();g.shadowColor='rgba(26,34,56,.22)';g.shadowBlur=22;g.shadowOffsetY=9;fn();g.restore()};

const LEN=8,scene=t=>{
const fix=ease((t-4.1)/.7)*(1-ease((t-7.5)/.5)),cut=ease((t-3.2)/.7)*(1-ease((t-7.5)/.5)),head=t<3.2?t/3.2*.62:t<5?.62:mix(.62,1,ease((t-5)/2.3));
shadow(()=>{g.fillStyle='#17181b';g.beginPath();g.roundRect(20,34,460,300,20);g.fill()});
/* the video fills the player, the graph sits on its time line like the one YouTube shows */
frame(head*20,30,44,440,238,12);g.fillStyle='rgba(15,16,19,.5)';g.beginPath();g.roundRect(30,44,440,238,12);g.fill();
const X0=44,W=412,B=282,top=108,X=u=>X0+u*W,h=u=>{const slope=1-.28*u,drop=ease((u-.42)/.1)*.44,sag=drop*(1-fix);return B-(B-top)*(slope-sag+Math.sin(u*9)*.012)+Math.sin(cl((t-4.1)/1.1)*P*3)*6*(1-cl((t-4.1)/1.1))*ease((u-.4)/.2)*(t>4.1&&t<5.2)};
const q=new Path2D;for(let i=0;i<=80;i++){const u=i/80;i?q.lineTo(X(u),h(u)):q.moveTo(X(u),h(u))}const a=new Path2D(q);a.lineTo(X(1),B);a.lineTo(X(0),B);a.closePath();g.fillStyle='rgba(249,115,22,.34)';g.fill(a);line(q,O,5);
/* controls */
g.fillStyle='rgba(255,255,255,.28)';g.beginPath();g.roundRect(X0,294,W,6,3);g.fill();g.fillStyle='#ff3d3d';g.beginPath();g.roundRect(X0,294,W*head,6,3);g.fill();g.beginPath();g.arc(X(head),297,8,0,7);g.fill();g.fillStyle='#fff';g.beginPath();g.moveTo(X0,308);g.lineTo(X0+13,316);g.lineTo(X0,324);g.fill();g.font='600 12px system-ui';g.textAlign='left';g.fillText('0:'+String(Math.floor(head*20)).padStart(2,'0')+' / 0:20',X0+22,320);
/* the slow part of the video, which the critics pull out */
const bx=X(.4),bw=W*.16;if(t>2.2&&cut<1){g.save();g.globalAlpha=ease((t-2.2)/.4)*(1-ease((cut-.55)/.45));g.translate(0,cut*50);shadow(()=>{g.fillStyle='#ffc533';g.beginPath();g.roundRect(bx,287,bw,20,5);g.fill()});g.fillStyle=N;for(let i=0;i<5;i++){g.fillRect(bx+6+i*12.5,290,6,3.5);g.fillRect(bx+6+i*12.5,300.5,6,3.5)}g.restore()}
/* viewers ride the graph */
[['fan',.08],['casual',.2],['gamer',.33],['laugh',.47],['newbie',.62],['doubter',.78],['impatient',.93]].forEach(([id,u,],i)=>{const falls=u>.4,go=cl((t-1.1-(u-.4)*1.6)/.7),back=out((t-4.5-i*.08)/.6,1.6)*(1-ease((t-7.6)/.4)),party=t>5.3&&t<7.6?Math.abs(Math.sin((t-5.3)*6+i))*13:0;
 if(id==='impatient'||id==='doubter'){/* two of them leave at the drop, and come back when it is fixed */const e=cl((t-2.1-(id==='doubter'?.35:0))/.8);if(t<4.5+i*.08){if(e<=0)bot(id,X(u),h(u)-3,1.12,Math.atan2(h(u+.01)-h(u-.01),W*.02)*.5,t*11+i*4);dust(X(u),h(u),e);return}if(t>7.6){bot(id,X(u),h(u)-3,1.12,0,t*11+i*4);return}bot(id,X(u),h(u)-3-party,1.12,0,t*11+i*4,cl(back,0,1.3),cl(back,0,1.3));return}
 const wob=id==='laugh'&&t<4.1?Math.sin(t*9)*.5+.5:0;let uu=u;if(id==='laugh'&&t<4.1)uu=.4+((t*.55)%1)*.16;bot(id,X(uu),h(uu)-3-party-Math.abs(Math.sin(t*4+i))*2,1.12,Math.atan2(h(uu+.01)-h(uu-.01),W*.02)*(id==='laugh'?.9:.6)+wob*.2,t*11+i*4)});
/* critics */
const come=ease((t-2.4)/.8)*(1-ease((t-5.6)/.8)),pull=cut*70;if(come>0){g.globalAlpha=come;bot('pacing',bx-6,mix(400,356,come)+pull*.3,1.25,-.1+Math.sin(t*20)*.05*(cut>0&&cut<1),t*12);bot('ending',bx+bw+14,mix(400,356,come)+pull*.3,1.25,.1,t*12+6,-1);g.globalAlpha=1}}

/* ---- running: only while it is on screen, and one still picture for people who asked for less motion ---- */
let seen=true,t=0,last=0;const draw=()=>{const d=Math.min(2,devicePixelRatio||1),w=cv.clientWidth;if(!w)return;const W=Math.round(w*d),H=Math.round(w*.8*d);if(cv.width!==W){cv.width=W;cv.height=H}g.setTransform(W/500,0,0,W/500,0,0);g.clearRect(0,0,500,400);g.imageSmoothingQuality='high';g.translate(0,8);scene(t%LEN)};
film.onload=()=>{if(still){t=1;draw();addEventListener('resize',draw);return}new IntersectionObserver(e=>{seen=e[0].isIntersecting}).observe(cv);const loop=n=>{const dt=Math.min(.05,(n-last)/1000);last=n;if(seen){t+=dt;draw()}requestAnimationFrame(loop)};requestAnimationFrame(loop)};film.src='/scene.jpg'})();
