"""Browser smoke test for the separate playback interruption UI; no GPU work."""
import asyncio,json,subprocess,time
from pathlib import Path
from urllib.request import urlopen
import websockets
ROOT=Path(__file__).resolve().parents[1]; profile=ROOT/'outputs/interrupt_ui_test_20261215/edge_profile'; profile.mkdir(parents=True,exist_ok=True)
edge=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
args=[edge,'--headless=new','--remote-debugging-port=9337','--user-data-dir='+str(profile),'--no-first-run','--use-fake-device-for-media-stream','--use-fake-ui-for-media-stream','http://127.0.0.1:8000/ui/interrupt_experiment.html']
p=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
async def run():
 for _ in range(45):
  try:
   with urlopen('http://127.0.0.1:9337/json',timeout=1) as r: pages=json.load(r)
   target=next((x for x in pages if 'interrupt_experiment.html' in x.get('url','')),None)
   if target: break
  except OSError: pass
  await asyncio.sleep(1)
 else: raise RuntimeError('Browser did not start')
 async with websockets.connect(target['webSocketDebuggerUrl']) as ws:
  async def evaluate(expr,n):
   await ws.send(json.dumps({'id':n,'method':'Runtime.evaluate','params':{'expression':expr,'returnByValue':True,'awaitPromise':True}}))
   while True:
    msg=json.loads(await ws.recv())
    if msg.get('id')==n:
     if 'exceptionDetails' in msg.get('result',{}): raise RuntimeError(str(msg['result']['exceptionDetails']))
     return msg['result']['result'].get('value')
  await asyncio.sleep(2)
  result=await evaluate("(()=>{window.pauseCount=0; document.querySelector('#avatar').pause=()=>window.pauseCount++; document.querySelector('#stop-speaking').click(); return window.pauseCount})()",1)
  assert result==1,result
  result=await evaluate("(async()=>{document.querySelector('#mic').click();await new Promise(r=>setTimeout(r,1500));return {pauses:window.pauseCount,button:document.querySelector('#mic').textContent}})()",2)
  assert result['pauses']==2 and 'Stop' in result['button'],result
  result=await evaluate("(async()=>{window.fetch=()=>Promise.reject(new Error('intentional test failure'));document.querySelector('#text').value='test';document.querySelector('#form').requestSubmit();await new Promise(r=>setTimeout(r,100));return window.pauseCount})()",3)
  assert result==3,result
  print(json.dumps({'stop_button_pauses':True,'start_microphone_pauses':True,'send_text_pauses':True,'microphone':'simulated browser device','scope':'Only playback is interrupted; current render is not cancelled.'}),flush=True)
try: asyncio.run(asyncio.wait_for(run(),timeout=90))
finally:
 p.terminate()
 try:p.wait(timeout=10)
 except subprocess.TimeoutExpired: subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True,timeout=20)
