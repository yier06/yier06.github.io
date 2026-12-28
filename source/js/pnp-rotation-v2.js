
(()=>{
const root=document.getElementById('rotp27'),[scene,plot]=root.querySelectorAll('svg'),[cam,axis]=root.querySelectorAll('select'),angle=root.querySelector('input')
const zh=root.lang==='zh-CN'
const ink='var(--foreground)',a='var(--viz-series-1)',b='var(--viz-series-2)',mut='var(--muted-foreground)'
const line=(x,y,u,v,c,d='')=>'<path d="M'+x+' '+y+'L'+u+' '+v+'" stroke="'+c+'" stroke-width="1.6" stroke-dasharray="'+d+'"/>'
const txt=(x,y,t,c=ink,size=14,anchor='start')=>'<text fill="'+c+'" x="'+x+'" y="'+y+'" font-size="'+size+'" text-anchor="'+anchor+'">'+t+'</text>'
const dot=(x,y,c,r=4)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'
function draw(){
let w=root.clientWidth,h=Math.max(230,Math.min(315,w*.62)),i=cam.selectedIndex,j=axis.selectedIndex,z=+angle.value*Math.PI/180,C=w*.47,T=36,str='',sub='₁₂₃'
scene.setAttribute('height',h)
;[[.07,.87,.36,.095,.068],[.67,.91,.34,.09,-.064],[.93,.65,.29,.05,-.13]].forEach(([l,m,k,dx,dy],n)=>{
const X=w*l,Y=h*m,u=X+k*(C-X),v=Y+k*(T-Y),c=n===i?a:mut,r=h*.14
dx*=w;dy*=h
str+='<polygon points="'+[[u-dx,v-dy-r],[u+dx,v+dy-r],[u+dx,v+dy+r],[u-dx,v-dy+r]].map(q=>q.join(',')).join(' ')+'" stroke="'+c+'" stroke-width="'+(i===n?2:1)+'" fill="'+c+'" fill-opacity=".09"/>'
str+=line(X,Y,C,T,c,n===i?'':'5 4')+dot(X,Y,c)+dot(u,v,c,4.5)+txt(X,Y+17,'O'+sub[n],c,15,'middle')+txt(u+(n===1?-9:9),v+(n===2?-10:13),'x'+sub[n],ink,15,n===1?'end':'start')
})
scene.innerHTML=str+dot(C,T,ink,5)+txt(C,T-11,'X',ink,16,'middle')
let [x,y]=[[.2,-.1],[0,0],[-.3,.25]][i],s=Math.sin(z),c=Math.cos(z)
let exact=500*([(y*c-s)/(y*s+c),y/(c-x*s),x*s+y*c][j]-y),good=500*z*[-1-y*y,x*y,x][j],bad=500*z*[y*y,-x*y,x][j]
root.querySelector('output').textContent=angle.value+'°'
root.querySelector('#rotp-coord').textContent=(zh?'归一化坐标 (':'Normalized (')+x+', '+y+(zh?')　焦距 500 px　↓ v 正方向':') · 500 px · ↓ positive v')
let mid=94,scale=61/Math.max(.05,Math.abs(exact),Math.abs(good),Math.abs(bad)),g=line(12,mid,w-12,mid,mut,'4 4')
plot.setAttribute('height',187)
;[exact,good,bad].forEach((v,n)=>{
let u=w*(1+2*n)/6,t=mid+scale*v,col=[ink,a,b][n]
g+=txt(u,18,(zh?['直接投影','修正一阶式','原文式 (B)']:['Exact','Corrected','Eq. (B)'])[n],ink,w<320?11:13,'middle')+line(u,mid,u,t,col)+dot(u,t,col,4)+txt(u,180,(v>0?'+':'')+v.toFixed(w<355?3:4)+' px',ink,12,'middle')
})
plot.innerHTML=g
root.querySelector('.sr-live').textContent=plot.textContent
}
root.oninput=draw
root.onchange=draw
draw()
new ResizeObserver(draw).observe(root)
})()
