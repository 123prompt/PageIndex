import sys
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import os
import json
from pathlib import Path
from datetime import datetime
import shutil

sys.path.insert(0, str(Path(__file__).parent.parent))
from pageindex import PageIndexClient

app = FastAPI(title="PageIndex 知识库 API", description="文档上传、索引和智能问答服务")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent / "static"
UPLOAD_DIR = Path(__file__).parent / "uploads"
WORKSPACE_DIR = Path(__file__).parent / "workspace"

STATIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

client = PageIndexClient(workspace=WORKSPACE_DIR)

class DocumentResponse(BaseModel):
    doc_id: str
    doc_name: str
    doc_description: str
    type: str
    page_count: Optional[int] = None
    line_count: Optional[int] = None
    status: str
    created_at: str

class QueryRequest(BaseModel):
    doc_id: str
    question: str

class QueryResponse(BaseModel):
    doc_id: str
    question: str
    answer: str
    reasoning: Optional[str] = None

@app.post("/api/documents/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    try:
        filename = file.filename
        file_ext = os.path.splitext(filename)[1].lower()
        
        if file_ext not in ['.pdf', '.md', '.markdown']:
            raise HTTPException(status_code=400, detail="不支持的文件格式，仅支持PDF和Markdown")
        
        file_path = UPLOAD_DIR / filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        doc_id = client.index(str(file_path))
        doc_info = json.loads(client.get_document(doc_id))
        
        return DocumentResponse(
            doc_id=doc_id,
            doc_name=doc_info.get("doc_name", filename),
            doc_description=doc_info.get("doc_description", ""),
            type=doc_info.get("type", "pdf"),
            page_count=doc_info.get("page_count"),
            line_count=doc_info.get("line_count"),
            status="completed",
            created_at=datetime.now().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件处理失败: {str(e)}")

@app.get("/api/documents", response_model=List[DocumentResponse])
async def list_documents():
    documents = []
    for doc_id, doc in client.documents.items():
        doc_info = json.loads(client.get_document(doc_id))
        documents.append(DocumentResponse(
            doc_id=doc_id,
            doc_name=doc_info.get("doc_name", ""),
            doc_description=doc_info.get("doc_description", ""),
            type=doc_info.get("type", ""),
            page_count=doc_info.get("page_count"),
            line_count=doc_info.get("line_count"),
            status="completed",
            created_at=datetime.now().isoformat()
        ))
    return documents

@app.get("/api/documents/{doc_id}", response_model=DocumentResponse)
async def get_document(doc_id: str):
    try:
        doc_info = json.loads(client.get_document(doc_id))
        if "error" in doc_info:
            raise HTTPException(status_code=404, detail=doc_info["error"])
        return DocumentResponse(
            doc_id=doc_id,
            doc_name=doc_info.get("doc_name", ""),
            doc_description=doc_info.get("doc_description", ""),
            type=doc_info.get("type", ""),
            page_count=doc_info.get("page_count"),
            line_count=doc_info.get("line_count"),
            status="completed",
            created_at=datetime.now().isoformat()
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents/{doc_id}/structure")
async def get_document_structure(doc_id: str):
    try:
        result = client.get_document_structure(doc_id)
        data = json.loads(result)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents/{doc_id}/pages")
async def get_page_content(doc_id: str, pages: str = "1"):
    try:
        result = client.get_page_content(doc_id, pages)
        data = json.loads(result)
        if "error" in data:
            raise HTTPException(status_code=404, detail=data["error"])
        return data
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: str):
    try:
        doc_info = client.documents.get(doc_id)
        if not doc_info:
            raise HTTPException(status_code=404, detail="文档不存在")
        
        workspace_file = WORKSPACE_DIR / f"{doc_id}.json"
        if workspace_file.exists():
            workspace_file.unlink()
        
        meta_file = WORKSPACE_DIR / "_meta.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta.pop(doc_id, None)
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
        
        client.documents.pop(doc_id, None)
        
        return {"message": "文档删除成功", "doc_id": doc_id}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    try:
        from agents import Agent, Runner, function_tool
        from agents.stream_events import RawResponsesStreamEvent, RunItemStreamEvent
        from openai.types.responses import ResponseTextDeltaEvent, ResponseReasoningSummaryTextDeltaEvent
        
        doc_id = request.doc_id
        question = request.question
        
        @function_tool
        def get_document():
            return client.get_document(doc_id)
        
        @function_tool
        def get_document_structure():
            return client.get_document_structure(doc_id)
        
        @function_tool
        def get_page_content(pages: str):
            return client.get_page_content(doc_id, pages)
        
        agent = Agent(
            name="PageIndex",
            instructions="""
You are PageIndex, a document QA assistant.
TOOL USE:
- Call get_document() first to confirm status and page/line count.
- Call get_document_structure() to identify relevant page ranges.
- Call get_page_content(pages="5-7") with tight ranges; never fetch the whole document.
- Before each tool call, output one short sentence explaining the reason.
Answer based only on tool output. Be concise.
            """,
            tools=[get_document, get_document_structure, get_page_content],
            model=client.retrieve_model,
        )
        
        async def _run():
            streamed_run = Runner.run_streamed(agent, question)
            answer = ""
            reasoning = ""
            
            async for event in streamed_run.stream_events():
                if isinstance(event, RawResponsesStreamEvent):
                    if isinstance(event.data, ResponseReasoningSummaryTextDeltaEvent):
                        reasoning += event.data.delta
                    elif isinstance(event.data, ResponseTextDeltaEvent):
                        answer += event.data.delta
            
            return answer.strip(), reasoning.strip()
        
        answer, reasoning = await _run()
        
        return QueryResponse(
            doc_id=doc_id,
            question=question,
            answer=answer,
            reasoning=reasoning
        )
    except ImportError:
        raise HTTPException(status_code=501, detail="需要安装 openai-agents: pip install openai-agents")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"查询失败: {str(e)}")

app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)