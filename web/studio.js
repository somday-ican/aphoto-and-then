const studioVersion = "story-arc-v2";
const backendMismatch = "页面和后端版本不一致。请打开新版地址 http://127.0.0.1:7863/，或重启你自己启动的后端后刷新。";
let backendReady = false;
const $ = id => document.getElementById(id);
const state = {references:[], active:0, story:null, images:[], audios:[], page:0, busy:false};
let cards = [];
const reader = $("reader");
const hasSpeech = panel => Boolean(panel.narration?.trim() || panel.lines?.length);
const bookReady = () => Boolean(state.story && state.images.length === state.story.panels.length &&
  state.images.every(Boolean) && state.story.panels.every((panel,i) => !hasSpeech(panel) || state.audios[i]));
function addCard(index){
  const card = document.createElement("article");
  card.className = "card";
  card.innerHTML = '<h2>第 '+(index+1)+' 页</h2><div class="frame">等待生成插画</div><p class="script"></p><details><summary>查看动作衔接与完整生图提示词</summary><p class="states script"></p><label>本格画面描述 <small>可直接编辑，重画实时生效</small></label><textarea class="panel-prompt-edit" rows="3" maxlength="1000"></textarea><p class="prompt script"></p><button class="preview-prompt">融合调整并更新提示词预览</button></details><section class="panel-review"><h3>成图验收</h3><div class="checklist"></div><button class="prepare-fixes" hidden>将未通过项填入画面调整</button></section><details class="adjustment"><summary>调整这页的画面</summary><textarea aria-label="画面调整" rows="2" maxlength="500" placeholder="例如：把书包改成天蓝色，背景改成下雨的公园"></textarea><label class="edit-mode-toggle" hidden><input type="checkbox" class="edit-current" checked><span>基于当前插画局部修改（保留主角外形与画风，仅改调整项；取消勾选则融合提示词后重新构图）</span></label></details><div class="row"><button class="primary draw" disabled>生成这页插画</button><button class="voice" disabled>生成这页配音</button></div><p class="help" aria-live="polite"></p><audio controls hidden></audio>';
  $("panels").append(card);
  const get = query => card.querySelector(query);
  return {card, frame:get(".frame"), script:get(".script"), prompt:get(".prompt"), promptEdit:get(".panel-prompt-edit"), states:get(".states"), preview:get(".preview-prompt"), edit:get(".adjustment textarea"), editModeWrap:get(".edit-mode-toggle"), editCurrent:get(".edit-current"), draw:get(".draw"),
          voice:get(".voice"), status:get(".help"), audio:get("audio"), checklist:get(".checklist"), adjustment:get(".adjustment"), prepare:get(".prepare-fixes"), checks:[], revisionApplied:false};
}
const controls = ["upload","capture","detect","plan","voice-file","record","style","voice"];
function buttons(){
  controls.forEach(id => $(id).disabled = state.busy);
  $("detect").disabled ||= !state.references.length;
  $("plan").disabled ||= !backendReady;
  if($("remove-reference")) $("remove-reference").disabled=state.busy;
  cards.forEach((c,i) => { c.draw.disabled = state.busy || !state.story; c.voice.disabled = c.draw.disabled || (!state.story?.panels[i].narration?.trim() && !state.story?.panels[i].lines.length); c.preview.disabled=c.draw.disabled; c.edit.disabled=state.busy; c.promptEdit.disabled=state.busy || !state.story; c.editCurrent.disabled=state.busy || !state.images[i]; c.editModeWrap.hidden=!state.images[i]; c.prepare.disabled=state.busy; c.checks.forEach(check=>{check.select.disabled=state.busy || !state.images[i];}); });
  $("download").disabled = state.busy || !state.images.length || state.images.some(image => !image);
  $("generate-all").disabled = state.busy || !state.story || bookReady();
  $("generate-all").textContent = bookReady() ? "整本绘本已生成" :
    state.images.some(Boolean) || state.audios.some(Boolean) ? "继续生成整本绘本" : "生成整本绘本";
  $("open-reader").disabled = state.busy || !bookReady();
}
function notice(el,message,error=false){el.textContent=message;el.dataset.error=error;}
async function call(path,body){
  const options = body instanceof FormData ? {method:"POST",body} :
    body ? {method:"POST", headers:{"Content-Type":"application/json"},body:JSON.stringify(body)} : {};
  const result = await fetch("/api/"+path,{...options, cache:"no-store"});
  if (!result.ok){
    const response = result.headers.get("content-type")?.includes("json") ? await result.json() : await result.text();
    throw new Error(typeof response === "string" ? response :
      typeof response.detail === "string" ? response.detail : "请检查字段内容和文件格式。");
  }
  return result;
}
async function work(el,pending,fn){
  if(state.busy) return;
  state.busy=true; buttons(); notice(el,pending);
  try { await fn(); }
  catch(e) { notice(el,e.message || "操作失败，请重试。",true); }
  finally { state.busy=false; buttons(); }
}
function resetDraft(){
  stopAudio();
  if(reader.open) reader.close();
  $("reader-audio").removeAttribute("src"); $("reader-audio").load();
  $("reader-image").removeAttribute("src");
  state.story=null; state.images=[]; state.audios=[]; state.page=0; $("story-title").textContent="故事与分镜"; $("synopsis").textContent="";
  $("continuity").textContent="规划完成后，可以逐格查看动作、提示词和对白。";
  cards.forEach(c=>{
    const image=c.frame.querySelector("img"); if(image) URL.revokeObjectURL(image.src);
    c.frame.textContent="等待生成插画"; c.script.textContent=""; c.edit.value="";
    if(c.audio.src) URL.revokeObjectURL(c.audio.src);
    c.audio.removeAttribute("src"); c.audio.load(); c.audio.hidden=true;
  });
  cards=[]; $("panels").replaceChildren(); $("pager").hidden=true; renderOverview();
}
function overlay(){
  const photo=$("photo"), holder=$("preview"), target=$("boxes"); target.replaceChildren();
  if(!photo.naturalWidth) return;
  const factor=Math.min(holder.clientWidth/photo.naturalWidth,holder.clientHeight/photo.naturalHeight);
  const w=photo.naturalWidth*factor,h=photo.naturalHeight*factor;
  const l=(holder.clientWidth-w)/2,t=(holder.clientHeight-h)/2;
  (state.references[state.active]?.result?.objects || []).forEach(item=>{
    const [x1,y1,x2,y2]=item.box, box=document.createElement("div"), label=document.createElement("span");
    box.className="bbox"; box.style.left=l+x1*w+"px"; box.style.top=t+y1*h+"px";
    box.style.width=(x2-x1)*w+"px"; box.style.height=(y2-y1)*h+"px";
    label.textContent=item.confidence == null ? (item.label || "前景区域") : item.label+" "+Math.round(item.confidence*100)+"%"; box.append(label); target.append(box);
  });
}
new ResizeObserver(overlay).observe($("preview"));
$("photo").addEventListener("load",overlay);
function showReference(index){
  const reference=state.references[index];
  state.active=index;
  $("placeholder").hidden=Boolean(reference);
  if(reference) $("photo").src=reference.url;
  else $("photo").removeAttribute("src");
  $("boxes").replaceChildren();
  $("reference-list").replaceChildren();
  state.references.forEach((item,i)=>{
    const button=document.createElement("button");
    button.textContent="图 "+(i+1);
    button.title=item.file.name;
    button.classList.toggle("primary",i===index);
    button.setAttribute("aria-pressed",String(i===index));
    button.onclick=()=>showReference(i);
    $("reference-list").append(button);
  });
  if(reference){
    const remove=document.createElement("button");
    remove.textContent="移除当前图";
    remove.id="remove-reference";
    remove.disabled=state.busy;
    remove.onclick=()=>{
      if(state.busy) return;
      URL.revokeObjectURL(reference.url);
      state.references.splice(index,1);
      showReference(Math.max(0,Math.min(index,state.references.length-1)));
      resetDraft(); buttons();
      notice($("vision-status"),"已移除图片。请核对观察里的图号和文字。");
    };
    $("reference-list").append(remove);
  }
}
for(const id of ["upload","capture"]) $(id).addEventListener("change",event=>{
  const incoming=[...event.target.files];
  event.target.value="";
  if(!incoming.length) return;
  if(incoming.some(file=>file.size>8*1024*1024)){notice($("vision-status"),"每张图须小于 8 MiB。",true);return;}
  if(incoming.length+state.references.length>4){notice($("vision-status"),"最多添加 4 张参考图。",true);return;}
  const first=state.references.length;
  state.references.push(...incoming.map(file=>({file,url:URL.createObjectURL(file),result:null})));
  showReference(first); resetDraft(); buttons();
  notice($("vision-status"),"已添加 "+incoming.length+" 张图，可以识别或直接补写角色观察。");
});
$("detect").onclick=()=>work($("vision-status"),"正在识别参考图主体与外观细节…",async()=>{
  const pending=state.references.filter(ref=>!ref.result);
  if(!pending.length){notice($("vision-status"),"这些图已经分析过，可直接修正下方角色观察。");return;}
  const notes=[], failed=[];
  let hybridCount=0;
  for(const ref of pending){
    const index=state.references.indexOf(ref)+1;
    const form=new FormData(); form.append("photo",ref.file);
    try{
      ref.result=await (await call("analyze",form)).json();
      if(ref.result.vision_source==="hybrid") hybridCount++;
      notes.push("图 "+index+"："+ref.result.description);
    }catch(error){failed.push("图 "+index+"："+error.message);}
  }
  const current=$("observation").value.trim();
  $("observation").value=[current,...notes].filter(Boolean).join("\n\n");
  overlay();
  const okMsg=hybridCount ? "已通过视觉大模型与本地几何分析识别主体和随身物品，请核对或补充细节。" : "已提取本地外观特征。请按图号补充角色姓名、服装或配饰。";
  notice($("vision-status"),failed.length ? failed.join("；") : okMsg,Boolean(failed.length));
});
$("plan").onclick=()=>work($("story-status"),"正在扩写故事、设计有声分镜并审稿…",async()=>{
  const observation=$("observation").value.trim(), request=$("request").value.trim();
  if(!request) throw new Error("请写一句故事灵感。");
  const script=await (await call("plan",{observation,request,style:$("style").value,voice:$("voice").value})).json();
  if(!script || !Array.isArray(script.panels) || !Array.isArray(script.image_prompts) ||
     script.image_prompts.length !== script.panels.length || script.image_prompts.some(prompt=>typeof prompt!=="string" || !prompt.trim())){
    backendReady=false;
    throw new Error(backendMismatch);
  }
  resetDraft(); state.story=script;
  $("story-title").textContent=script.title;
  $("synopsis").textContent=script.synopsis;
  $("continuity").textContent="固定场景："+script.setting+"｜跨页特征："+script.continuity;
  state.images=Array(script.panels.length).fill(null);
  state.audios=Array(script.panels.length).fill(null);
  cards=script.panels.map((p,i)=>{const c=addCard(i); const voices=Object.fromEntries(script.characters.map(actor=>[actor.name,actor.voice_id]));
    const spoken=p.lines.map(l=>l.speaker+"（"+voices[l.speaker]+"）："+l.text);
    if(p.narration?.trim()) spoken.unshift("旁白："+p.narration.trim());
    c.card.querySelector("h2").textContent="第 "+(i+1)+" 页 · "+p.beat;
    c.script.textContent=p.action+"\n\n"+(spoken.length ? spoken.join("\n") : "这一页是静默画面。");
    c.states.textContent="出场角色："+(p.visible_characters.join("、")||"无")+"\n开始状态："+p.state_before+"\n结束状态："+p.state_after; c.promptEdit.value=p.prompt; c.prompt.textContent=script.image_prompts[i]; addChecklist(c,p.visual_checks); bindCard(c,i); return c;});
  showPage(0);
  notice($("story-status"),"已规划 "+script.panels.length+" 格，已完成文本审稿。生图前可逐格查看完整提示词和验收项。");
  $("result").scrollIntoView({block:"start",behavior:"smooth"});
});
function reviewStatus(card, index){
  if(!state.images[index]) return "待生成";
  if(card.checks.some(check=>check.select.value==="fix")) return "需修正";
  if(card.checks.length && card.checks.every(check=>check.select.value==="pass")) return "通过";
  return "待核对";
}
function renderOverview(){
  const list=$("overview-cards");
  $("overview").hidden=!cards.length;
  list.replaceChildren();
  cards.forEach((card,i)=>{
    const button=document.createElement("button"), caption=document.createElement("span");
    button.className="overview-panel";
    const image=card.frame.querySelector("img");
    if(image){
      const thumb=document.createElement("img");
      thumb.src=image.src; thumb.alt="";
      button.append(thumb);
    }
    const status=reviewStatus(card,i);
    caption.textContent="第 "+(i+1)+" 格 · "+status;
    button.dataset.status=status;
    button.append(caption);
    button.setAttribute("aria-pressed",String(i===state.page));
    button.onclick=()=>{showPage(i);card.card.scrollIntoView({block:"start",behavior:"smooth"});};
    list.append(button);
  });
}
function addChecklist(card, checks){
  card.checks=(checks || []).map(text=>{
    const row=document.createElement("label"), label=document.createElement("span"), select=document.createElement("select");
    row.className="check-row";
    label.textContent=text;
    for(const [name,value] of [["待核对","pending"],["通过","pass"],["需修正","fix"]])
      select.add(new Option(name,value));
    select.disabled=true;
    select.onchange=()=>{
      card.prepare.hidden=!card.checks.some(check=>check.select.value==="fix");
      renderOverview();
    };
    row.append(label,select);
    card.checklist.append(row);
    return {text,select};
  });
  card.prepare.onclick=()=>{
    const selected=card.checks.filter(check=>check.select.value==="fix");
    const instruction="必须满足："+selected.map(check=>check.text).join("；");
    if(!card.edit.value.includes(instruction)){
      const updated=[card.edit.value.trim(),instruction].filter(Boolean).join("；");
      if(updated.length>card.edit.maxLength){
        notice(card.status,"调整已接近字数上限，请先精简原有文字。",true);
        return;
      }
      card.edit.value=updated;
      card.edit.dispatchEvent(new Event("input"));
    }
    card.adjustment.open=true;
    card.edit.focus();
    notice(card.status,"修改要求已整理。可直接重画（支持基于当前图局部修改或融合重写提示词）。");
  };
}
function stopAudio(){
  for(const card of cards){card.audio.pause();card.audio.currentTime=0;}
  const player=$("reader-audio"); player.pause(); player.currentTime=0;
}
function renderReader(index){
  const panel=state.story.panels[index], picture=cards[index].frame.querySelector("img");
  $("reader-title").textContent=state.story.title;
  document.querySelector(".reader-kicker").textContent="第 "+(index+1)+" 页 · "+panel.beat;
  $("reader-image").src=picture?.src || "";
  $("reader-image").alt="第 "+(index+1)+" 页插画";
  const copy=$("reader-copy"); copy.replaceChildren();
  const paragraphs=[];
  if(panel.narration?.trim()) paragraphs.push(panel.narration.trim());
  for(const line of panel.lines) paragraphs.push(line.speaker+"：“"+line.text+"”");
  if(!paragraphs.length) paragraphs.push("这一页是静默画面。");
  for(const text of paragraphs){const p=document.createElement("p");p.textContent=text;copy.append(p);}
  const audio=$("reader-audio");
  if(cards[index].audio.src){
    audio.src=cards[index].audio.src; audio.hidden=false;
    notice($("reader-status"),"翻页时会自动播放本页配音。也可以使用播放器重听。");
  }else{
    audio.removeAttribute("src"); audio.load(); audio.hidden=true;
    notice($("reader-status"),"本页没有配音。");
  }
  $("reader-number").textContent=(index+1)+" / "+cards.length;
  $("reader-back").disabled=index===0;
  $("reader-forward").disabled=index===cards.length-1;
}
function playPageAudio(){
  const player=reader.open ? $("reader-audio") : cards[state.page].audio;
  if(!player.src || player.hidden) return;
  player.currentTime=0;
  const started=player.play();
  if(started?.catch) started.catch(()=>{
    if(reader.open) notice($("reader-status"),"浏览器阻止了自动播放，请点播放器的播放键。",true);
  });
}
function showPage(index,{autoplay=true}={}){
  if(index<0 || index>=cards.length) return;
  stopAudio();
  state.page=index; $("pager").hidden=false;
  cards.forEach((c,i)=>c.card.hidden=i!==index);
  $("page-number").textContent=(index+1)+" / "+cards.length;
  $("back").disabled=index===0; $("forward").disabled=index===cards.length-1;
  if(reader.open) renderReader(index);
  renderOverview();
  if(autoplay) playPageAudio();
}
$("back").onclick=()=>showPage(state.page-1);
$("forward").onclick=()=>showPage(state.page+1);
$("reader-back").onclick=()=>showPage(state.page-1);
$("reader-forward").onclick=()=>showPage(state.page+1);
$("reader-close").onclick=()=>reader.close();
reader.addEventListener("close",stopAudio);
reader.addEventListener("keydown",event=>{
  if(event.target.tagName==="AUDIO") return;
  if(event.key==="ArrowLeft" || event.key==="ArrowRight"){
    event.preventDefault();
    showPage(state.page+(event.key==="ArrowRight" ? 1 : -1));
  }
});
function openReader(){
  if(!bookReady()) return;
  if(!reader.open) reader.showModal();
  showPage(state.page);
}
$("open-reader").onclick=openReader;
function panelRefContext(card,i){
    const adjustment=card.edit.value.trim();
    const hasOriginals=state.references.length>0;
    const hasAnchor=!hasOriginals && i>0 && Boolean(state.images[0] || state.images[i-1]);
    const useLocalEdit=Boolean(state.images[i] && adjustment && card.editCurrent.checked);
    const refCount=useLocalEdit ? (hasOriginals ? 1 : 0) : Math.min(state.references.length, 3);
    return {adjustment, hasAnchor, useLocalEdit, refCount};
}
async function renderPanel(card,i){
    const editedPrompt=card.promptEdit.value.trim();
    if(editedPrompt) state.story.panels[i].prompt=editedPrompt;
    const isRedraw=Boolean(state.images[i]);
    const {adjustment, hasAnchor, useLocalEdit, refCount}=panelRefContext(card,i);
    if(adjustment && !useLocalEdit && !card.revisionApplied){
      notice(card.status,"正在融合画面调整并消除提示词冲突…");
      try{
        const revised=await (await call("revise-prompt/"+i,{
          story:state.story, revision:adjustment, reference_count:refCount, has_style_anchor:hasAnchor, edit_current:false,
        })).json();
        state.story.panels[i].prompt=revised.panel_prompt;
        card.promptEdit.value=revised.panel_prompt;
        card.prompt.textContent=revised.prompt;
        card.revisionApplied=true;
      }catch{}
    }
    const form=new FormData(); form.append("story",JSON.stringify(state.story));
    form.append("revision",useLocalEdit ? adjustment : (card.revisionApplied ? "" : adjustment));
    form.append("edit_mode",useLocalEdit ? "edit" : "generate");
    if(isRedraw) form.append("seed",String(Math.floor(Math.random()*1900000000)+1));
    for(const ref of state.references) form.append("photo",ref.file);
    if(useLocalEdit){
      form.append("current",state.images[i],"current.png");
    }else if(i>0){
      if(state.images[0]) form.append("anchor",state.images[0],"anchor.png");
      if(state.images[i-1]) form.append("previous",state.images[i-1],"previous.png");
    }
    const blob=await (await call("illustrate/"+i,form)).blob();
    const previous=card.frame.querySelector("img"); if(previous) URL.revokeObjectURL(previous.src);
    const img=new Image(); img.alt="第 "+(i+1)+" 格插画"; img.src=URL.createObjectURL(blob);
    state.images[i]=blob; card.frame.replaceChildren(img); card.draw.textContent="重画这格";
    card.editModeWrap.hidden=false; card.revisionApplied=false;
    card.checks.forEach(check=>{check.select.value="pending";}); card.prepare.hidden=true; renderOverview();
    notice(card.status,useLocalEdit ? "已基于当前插画完成局部修改。" : "插画已更新。");
}
async function renderAudio(card,i){
    const blob=await (await call("narrate/"+i,{story:state.story})).blob();
    card.audio.pause();
    if(card.audio.src) URL.revokeObjectURL(card.audio.src);
    card.audio.src=URL.createObjectURL(blob);
    card.audio.hidden=false;
    state.audios[i]=blob;
    notice(card.status,"本页配音已生成。");
}
function bindCard(card,i){
  card.promptEdit.addEventListener("input",()=>{
    if(card.promptEdit.value.trim()) state.story.panels[i].prompt=card.promptEdit.value.trim();
    card.prompt.textContent="本格描述已改动，可点击「融合调整并更新提示词预览」查看完整提示词。";
  });
  card.edit.addEventListener("input",()=>{
    card.revisionApplied=false;
    card.prompt.textContent=card.edit.value.trim() ? "画面调整尚未预览，请点击「融合调整并更新提示词预览」或直接重画。" : state.story.image_prompts[i];
  });
  card.editCurrent.addEventListener("change",()=>{
    if(card.edit.value.trim()) card.prompt.textContent="修改方式已切换，请点击「融合调整并更新提示词预览」查看实际提示词。";
  });
  card.preview.onclick=()=>work(card.status,"正在整理完整提示词…",async()=>{
    const editedPrompt=card.promptEdit.value.trim();
    if(editedPrompt) state.story.panels[i].prompt=editedPrompt;
    const {adjustment, hasAnchor, useLocalEdit, refCount}=panelRefContext(card,i);
    if(adjustment && !useLocalEdit && !card.revisionApplied){
      const reply=await (await call("revise-prompt/"+i,{
        story:state.story, revision:adjustment, reference_count:refCount, has_style_anchor:hasAnchor, edit_current:false,
      })).json();
      state.story.panels[i].prompt=reply.panel_prompt;
      card.promptEdit.value=reply.panel_prompt;
      card.prompt.textContent=reply.prompt;
      card.revisionApplied=true;
      notice(card.status,"已融合画面调整并消除冲突，下方即实际发送的完整提示词。");
      return;
    }
    const reply=await (await call("image-prompt/"+i,{
      story:state.story, revision:useLocalEdit ? adjustment : "", reference_count:refCount,
      has_style_anchor:useLocalEdit ? false : hasAnchor, edit_current:useLocalEdit,
    })).json();
    card.prompt.textContent=reply.prompt; notice(card.status,"已更新实际发送给生图模型的完整提示词预览。");
  });
  card.draw.onclick=()=>work(card.status,"正在生成第 "+(i+1)+" 格插画…",()=>renderPanel(card,i));
  card.voice.onclick=()=>work(card.status,"正在合成旁白与角色对白…",async()=>{
    await renderAudio(card,i);
    if(state.page===i) playPageAudio();
  });
}
$("generate-all").onclick=()=>work($("story-status"),"正在生成整本有声绘本…",async()=>{
  for(const [i,card] of cards.entries()){
    showPage(i,{autoplay:false});
    if(!state.images[i]){
      notice($("story-status"),"第 "+(i+1)+" / "+cards.length+" 页：正在生成插画…");
      try{await renderPanel(card,i);}
      catch(error){notice(card.status,error.message,true);throw new Error("第 "+(i+1)+" 页插画失败："+error.message+" 已完成的页面会保留，可点击继续生成。");}
    }
    if(hasSpeech(state.story.panels[i]) && !state.audios[i]){
      notice($("story-status"),"第 "+(i+1)+" / "+cards.length+" 页：正在合成配音…");
      try{await renderAudio(card,i);}
      catch(error){notice(card.status,error.message,true);throw new Error("第 "+(i+1)+" 页配音失败："+error.message+" 已完成的页面会保留，可点击继续生成。");}
    }
  }
  showPage(0,{autoplay:false});
  notice($("story-status"),"整本有声绘本已生成。点击“翻页阅读”即可逐页观看和收听。");
  openReader();
});
$("download").onclick=()=>work($("story-status"),"正在准备合图…",async()=>{
  const imgs=await Promise.all(state.images.map(image => createImageBitmap(image)));
  const ratio=Math.max(0.75, Math.min(1.6, imgs[0].width/imgs[0].height));
  const w=Math.round(Math.min(840, 640*ratio)), h=Math.round(w/ratio), margin=28;
  const title=state.story?.title?.trim() || "", header=title ? 68 : 0;
  const cols=imgs.length===1 ? 1 : 2, rows=Math.ceil(imgs.length/cols);
  const canvas=document.createElement("canvas");
  canvas.width=cols*w+(cols+1)*margin; canvas.height=header+rows*(h+margin)+margin;
  const ctx=canvas.getContext("2d"); ctx.fillStyle="#382b51"; ctx.fillRect(0,0,canvas.width,canvas.height);
  if(title){
    ctx.fillStyle="#faf6ee"; ctx.font='700 34px Georgia,"Microsoft YaHei",sans-serif';
    ctx.textAlign="center"; ctx.textBaseline="middle";
    ctx.fillText(title, canvas.width/2, header/2+margin/2, canvas.width-2*margin);
  }
  imgs.forEach((img,i)=>{
    const cellX=margin+(i%cols)*(w+margin), cellY=header+margin+Math.floor(i/cols)*(h+margin);
    const s=Math.min(w/img.width, h/img.height), dw=img.width*s, dh=img.height*s;
    const dx=cellX+(w-dw)/2, dy=cellY+(h-dh)/2;
    ctx.drawImage(img, dx, dy, dw, dh); img.close();
    const beat=state.story?.panels?.[i]?.beat;
    const label=beat ? (i+1)+" · "+beat : "第 "+(i+1)+" 页";
    ctx.font='700 22px "Microsoft YaHei",system-ui,sans-serif';
    const padX=14, bh=38, bw=Math.ceil(ctx.measureText(label).width)+padX*2;
    const bx=dx+14, by=dy+14, r=19;
    ctx.save(); ctx.beginPath();
    ctx.moveTo(bx+r,by); ctx.arcTo(bx+bw,by,bx+bw,by+bh,r); ctx.arcTo(bx+bw,by+bh,bx,by+bh,r);
    ctx.arcTo(bx,by+bh,bx,by,r); ctx.arcTo(bx,by,bx+bw,by,r); ctx.closePath();
    ctx.fillStyle="rgba(41,36,58,0.84)"; ctx.fill();
    ctx.strokeStyle="rgba(255,253,250,0.65)"; ctx.lineWidth=2; ctx.stroke();
    ctx.fillStyle="#fffdfa"; ctx.textAlign="left"; ctx.textBaseline="middle";
    ctx.fillText(label, bx+padX, by+bh/2+1); ctx.restore();
  });
  const safeName=(title || "漫画合图").replace(/[\\/:*?"<>|]/g,"_")+"-合图.png";
  const a=document.createElement("a"); a.download=safeName; a.href=canvas.toDataURL("image/png"); a.click();
  notice($("story-status"),"合图已准备下载。");
});
async function speech(blob){
  await work($("story-status"),"正在转写…",async()=>{
    const data=new FormData(); data.append("audio",blob,"story.wav");
    const reply=await (await call("transcribe",data)).json();
    $("request").value=reply.text; notice($("story-status"),"请核对转写内容，再规划分镜。");
  });
}
$("voice-file").onchange=e=>{const file=e.target.files[0];e.target.value="";if(file) speech(file);};
let recorder, tracks, chunks, recordingTimer;
async function wav(blob){
  const decoder=new AudioContext();
  try {
    const decoded=await decoder.decodeAudioData(await blob.arrayBuffer()), rate=16000;
    const context=new OfflineAudioContext(1,Math.max(1,Math.ceil(decoded.duration*rate)),rate);
    const node=context.createBufferSource(); node.buffer=decoded;node.connect(context.destination);node.start();
    const samples=(await context.startRendering()).getChannelData(0);
    const view=new DataView(new ArrayBuffer(44+2*samples.length));
    function ascii(at, text){[...text].forEach((c,i)=>view.setUint8(at+i,c.charCodeAt(0)));}
    ascii(0,"RIFF");view.setUint32(4,36+2*samples.length,true);ascii(8,"WAVEfmt ");
    view.setUint32(16,16,true);view.setUint16(20,1,true);view.setUint16(22,1,true);
    view.setUint32(24,rate,true);view.setUint32(28,rate*2,true);view.setUint16(32,2,true);view.setUint16(34,16,true);
    ascii(36,"data");view.setUint32(40,2*samples.length,true);
    samples.forEach((x,i)=>view.setInt16(44+2*i,Math.max(-1,Math.min(1,x))*32767,true));
    return new Blob([view.buffer],{type:"audio/wav"});
  } finally {await decoder.close();}
}
$("record").onclick=async()=>{
  try {
    if(recorder?.state==="recording"){recorder.stop();return;}
    tracks=await navigator.mediaDevices.getUserMedia({audio:true});
    recorder=new MediaRecorder(tracks); chunks=[];
    recorder.ondataavailable=e=>{if(e.data.size) chunks.push(e.data);};
    recorder.onstop=async()=>{
      clearTimeout(recordingTimer); tracks.getTracks().forEach(t=>t.stop());
      $("record").textContent="录音";
      try{await speech(await wav(new Blob(chunks,{type:recorder.mimeType}))); }
      catch {notice($("story-status"),"录音无法转换。可上传 WAV 或直接输入。",true);}
    };
    recorder.start(); $("record").textContent="停止并转写";recordingTimer=setTimeout(()=>recorder.stop(),60000);
  } catch { tracks?.getTracks().forEach(t=>t.stop()); notice($("story-status"),"麦克风不可用，可上传 WAV 或直接输入。",true); }
};
buttons();
call("templates").then(result=>result.json()).then(data=>{
  if(data?.version!==studioVersion ||
     ["style","voice"].some(id=>typeof data[id]!=="string" || !data[id].trim())){
    throw new Error(backendMismatch);
  }
  for(const id of ["style","voice"]){
    $(id).placeholder=data[id];
    if(!$(id).value || $(id).value === "undefined") $(id).value=data[id];
  }
  backendReady=true;
  buttons();
}).catch(e=>notice($("story-status"),e.message,true));
