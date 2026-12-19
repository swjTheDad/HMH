"""Call the installed stdio MCP server from this or a future shell session."""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
from datetime import timedelta
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

async def main(a):
    directory=Path(a.output);directory.mkdir(parents=True,exist_ok=True)
    mcp_root=Path(os.environ.get('OBJ_RETARGET_BLENDER_MCP_ROOT', str(Path.home() / 'tools/blender-mcp')))
    params=StdioServerParameters(command=str(mcp_root / '.venv/bin/python'),args=[str(Path(__file__).with_name('blender_instance_launch.py'))],env={**os.environ,'DISABLE_TELEMETRY':'true'})
    async with stdio_client(params) as (reader,writer):
        async with ClientSession(reader,writer,read_timeout_seconds=timedelta(seconds=120)) as session:
            await session.initialize()
            if a.list:
                result=await session.list_tools()
                result={'tools':[x.model_dump(mode='json') for x in result.tools]}
                (directory/'tools.json').write_text(json.dumps(result,indent=2))
                print(json.dumps({'tools':[x['name'] for x in result['tools']],'count':len(result['tools'])}));return
            args=json.loads(Path(a.arguments_file).read_text()) if a.arguments_file else json.loads(a.arguments)
            if a.code_file:args['code']=Path(a.code_file).read_text()
            result=await session.call_tool(a.tool,args)
            content=[]
            for i,item in enumerate(result.content):
                if item.type=='image':
                    extension='png' if item.mimeType=='image/png' else 'jpg'
                    path=directory/f'{a.tool}_{i}.{extension}';path.write_bytes(base64.b64decode(item.data))
                    content.append({'type':'image','path':str(path),'mimeType':item.mimeType})
                elif item.type=='text':content.append({'type':'text','text':item.text})
                else:content.append({'type':item.type})
            # Upstream execute_blender_code reports Python exceptions as plain
            # text even when MCP isError is false. Do not report false success.
            execution_error=any(x.get('type')=='text' and x.get('text','').lstrip().startswith('Error executing code:') for x in content)
            failed=bool(result.isError) or execution_error
            report={'tool':a.tool,'isError':failed,'content':content}
            (directory/(a.tool+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
            print(json.dumps(report,ensure_ascii=False))
            if failed:return 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--tool',default='get_scene_info')
    p.add_argument('--arguments',default='{}');p.add_argument('--arguments-file');p.add_argument('--code-file')
    default_state=os.environ.get('OBJ_RETARGET_BLENDER_STATE') or os.environ.get('HMH_BLENDER_STATE') or str(Path.home()/'.cache/hmh/blender-mcp')
    p.add_argument('--output',default=str(Path(default_state)/'checks'));raise SystemExit(asyncio.run(main(p.parse_args())) or 0)
