from pathlib import Path
import subprocess,sys,os
root=Path(__file__).resolve().parent
for label in ['qwen7','llama3','llama8','qwen14']:
    dest=root/'private_results'/label
    dest.mkdir(parents=True,exist_ok=True)
    print('START',label,flush=True)
    with (dest/'execution.log').open('w') as log:
        result=subprocess.run([sys.executable,'-B',str(root/'run_benchmark.py'),'--model',label],cwd=root,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
    print('FINISH',label,'exit',result.returncode,flush=True)
