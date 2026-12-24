/* YouTube Short Copilot: a draft Short goes in, a publish plan comes out.
   Built with https://github.com/freddyp3/architecture-diagram-kit */
const DIAGRAM={
 title:'YouTube Short Copilot',
 canvas:[1634,800], card:{layout:'stacked',w:160},
 nodes:{
  creator:{label:'Creator',    icon:'user',   x:140, y:252},
  claude: {label:'Claude',     icon:'claude', x:356, y:252},
  mcp:    {label:'MCP server', icon:'mcp',    x:572, y:252},
 },
 groups:{
  features: {label:'feature extraction', x:708, y:165, join:'plus', tiles:[
   {icon:'gemini',label:'Gemini'}, {icon:'ffmpeg',label:'FFmpeg'}]},
  retention:{label:'retention prediction', x:1064, y:60, w:470, h:174, join:'plus', tiles:[
   {icon:'gemini',label:'LLM judge'}, {icon:'tree',label:'Random forest'}, {icon:'regression',label:'Ridge regression'}]},
  audience: {label:'audience reaction', x:1064, y:270, w:470, h:174, join:'plus', tiles:[
   {icon:'comment',label:'Past comments'}, {icon:'claude',label:'Web search'}]},
  plan:     {label:"Claude's publish plan", x:340, y:470, w:456, h:270, image:'images/publish-plan.svg'},
 },
 edges:{
  ask:     'M220 252H276',
  call:    'M436 252H492',
  extract: 'M652 252H708',
  predict: 'M1008 222H1036V147H1064',
  react:   'M1008 282H1036V357H1064',
  curve:   'M1534 147H1574V635H796',
  comments:'M1299 444V565H796',
  answer:  'M340 605H140V322',
 },
 steps:[
  {at:['creator']}, {along:['ask'],dur:.5}, {at:['claude']}, {along:['call'],dur:.5}, {at:['mcp']}, {along:['extract'],dur:.5}, {at:['features']},
  {along:['predict'],dur:.6}, {at:['retention']}, {open:'retention'}, {along:['react'],dur:.6}, {at:['audience']}, {open:'audience'},
  {along:['curve','comments'],dur:1.4}, {at:['plan']}, {along:['answer'],dur:.8}, {at:['creator']},
 ],
 details:{
  retention:{title:'retention prediction', input:{label:'Draft features',icon:'list'}, rows:[
   {steps:[{label:'Embed timeline',icon:'embed'},{label:'Find similar Shorts',icon:'cards'},{label:'LLM judge',icon:'gemini'}], result:'drop-off points · middle retention', glyph:'drop'},
   {steps:[{label:'Structure features',icon:'list-grey'},{label:'Random forest',icon:'tree'}], result:'opening · ending retention', glyph:'bars'},
   {steps:[{label:'Split into moments',icon:'slices'},{label:'Ridge regression',icon:'regression'}], result:'moment-by-moment curve', glyph:'curve'},
  ]},
  audience:{title:'audience reaction', input:{label:'Draft features',icon:'list'}, rows:[
   {steps:[{label:'Find similar Shorts',icon:'cards'},{label:'Real comments',icon:'comment'},{label:'Group by theme',icon:'group'}], result:'past comment themes', glyph:'chat'},
   {steps:[{label:'Find topics',icon:'hashtag'},{label:'Claude web search',icon:'claude'}], result:'current community talk', glyph:'globe'},
  ]},
 },
 /* Official logo, from Simple Icons (CC0) */
 icons:{
  mcp:'<g transform="translate(-14 -14) scale(1.1667)"><path fill="var(--ink)" d="M13.85 0a4.16 4.16 0 0 0-2.95 1.217L1.456 10.66a.835.835 0 0 0 0 1.18.835.835 0 0 0 1.18 0l9.442-9.442a2.49 2.49 0 0 1 3.541 0 2.49 2.49 0 0 1 0 3.541L8.59 12.97l-.1.1a.835.835 0 0 0 0 1.18.835.835 0 0 0 1.18 0l.1-.098 7.03-7.034a2.49 2.49 0 0 1 3.542 0l.049.05a2.49 2.49 0 0 1 0 3.54l-8.54 8.54a1.96 1.96 0 0 0 0 2.755l1.753 1.753a.835.835 0 0 0 1.18 0 .835.835 0 0 0 0-1.18l-1.753-1.753a.266.266 0 0 1 0-.394l8.54-8.54a4.185 4.185 0 0 0 0-5.9l-.05-.05a4.16 4.16 0 0 0-2.95-1.218c-.2 0-.401.02-.6.048a4.17 4.17 0 0 0-1.17-3.552A4.16 4.16 0 0 0 13.85 0m0 3.333a.84.84 0 0 0-.59.245L6.275 10.56a4.186 4.186 0 0 0 0 5.902 4.186 4.186 0 0 0 5.902 0L19.16 9.48a.835.835 0 0 0 0-1.18.835.835 0 0 0-1.18 0l-6.985 6.984a2.49 2.49 0 0 1-3.54 0 2.49 2.49 0 0 1 0-3.54l6.983-6.985a.835.835 0 0 0 0-1.18.84.84 0 0 0-.59-.245"/></g>',
 },
};
