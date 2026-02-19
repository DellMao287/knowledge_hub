"""
文档解析 Agent — 多模态文档解析，支持 PDF / 图片 / 表格 / 纯文本

核心能力:
  1. PDF 解析（文字 + 嵌入图片 + 表格）
  2. 图片 OCR + LLM 视觉理解
  3. 表格结构化提取
  4. 智能分块（基于语义的Chunking）与元数据标注
  5. 上下文保持（Chunk间关联）
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import settings
from utils import get_logger, retry_on_failure

logger = get_logger(__name__)


class DocType(str, Enum):
    """文档类型枚举"""
    PDF = "pdf"
    IMAGE = "image"
    TABLE = "table"
    TEXT = "text"
    MARKDOWN = "markdown"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class DocumentChunk:
    """一个文档块，携带内容 + 元数据"""
    content: str
    doc_id: str
    chunk_index: int
    doc_type: DocType
    metadata: Dict[str, Any] = field(default_factory=dict)
    embedding: Optional[List[float]] = None

    @property
    def chunk_id(self) -> str:
        return f"{self.doc_id}#chunk-{self.chunk_index}"


@dataclass(frozen=True)
class ParsedDocument:
    """解析后的完整文档"""
    doc_id: str
    doc_type: DocType
    title: str
    chunks: List[DocumentChunk]
    metadata: Dict[str, Any] = field(default_factory=dict)


class DocParserAgent:
    """
    文档解析 Agent

    工作流:
      classify → parse → smart_chunk → enrich_metadata → output
    """

    SUPPORTED_EXTENSIONS: Dict[str, DocType] = {
        ".pdf": DocType.PDF,
        ".png": DocType.IMAGE,
        ".jpg": DocType.IMAGE,
        ".jpeg": DocType.IMAGE,
        ".csv": DocType.TABLE,
        ".xlsx": DocType.TABLE,
        ".xls": DocType.TABLE,
        ".txt": DocType.TEXT,
        ".md": DocType.MARKDOWN,
    }

    # 默认分块配置
    DEFAULT_CHUNK_SIZE = 512
    DEFAULT_CHUNK_OVERLAP = 64
    
    # 智能分块配置
    MIN_CHUNK_SIZE = 256
    MAX_CHUNK_SIZE = 1024
    SENTENCE_SEPARATORS = re.compile(r'([。！？\n]+|(?<!\d)\.(?!\d))')
    PARAGRAPH_SEPARATORS = re.compile(r'(\n\n|\r\r|\r\n\r\n)')

    def __init__(self) -> None:
        self._llm = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            base_url=str(settings.openai_base_url),
            temperature=0,
        )

    # ── public API ───────────────────────────────────────────

    async def parse(self, file_path: str) -> List[DocumentChunk]:
        """解析单个文件，返回文档块列表"""
        doc_type = self._classify(file_path)
        doc_id = self._make_doc_id(file_path)
        logger.debug(f"Parsing file: {file_path}, type: {doc_type}")

        raw_texts: List[str] = []
        title = os.path.basename(file_path)
        
        try:
            if doc_type == DocType.PDF:
                raw_texts = await self._parse_pdf(file_path)
            elif doc_type == DocType.IMAGE:
                raw_texts = await self._parse_image(file_path)
            elif doc_type == DocType.TABLE:
                raw_texts = await self._parse_table(file_path)
            elif doc_type in (DocType.TEXT, DocType.MARKDOWN):
                raw_texts = self._parse_text(file_path)
            else:
                raw_texts = self._parse_text(file_path)
        except Exception as e:
            logger.error(f"Failed to parse file {file_path}: {e}", exc_info=True)
            raw_texts = [f"[解析失败: {e}]"]

        # 智能分块
        chunks = self._smart_chunking(raw_texts, doc_id, doc_type, file_path)
        
        # 丰富元数据
        chunks = self._enrich_metadata(chunks, title)
        
        logger.info(f"Parsed file {file_path} into {len(chunks)} chunks")
        return chunks

    async def parse_batch(self, file_paths: List[str]) -> List[DocumentChunk]:
        """批量解析多个文件"""
        all_chunks: List[DocumentChunk] = []
        for fp in file_paths:
            all_chunks.extend(await self.parse(fp))
        return all_chunks

    async def parse_to_document(self, file_path: str) -> ParsedDocument:
        """解析文件并返回完整文档对象"""
        doc_type = self._classify(file_path)
        doc_id = self._make_doc_id(file_path)
        title = os.path.basename(file_path)
        
        chunks = await self.parse(file_path)
        
        return ParsedDocument(
            doc_id=doc_id,
            doc_type=doc_type,
            title=title,
            chunks=chunks,
            metadata={"source": file_path, "file_name": title},
        )

    # ── classification ───────────────────────────────────────

    def _classify(self, file_path: str) -> DocType:
        ext = os.path.splitext(file_path)[1].lower()
        return self.SUPPORTED_EXTENSIONS.get(ext, DocType.UNKNOWN)

    @staticmethod
    def _make_doc_id(file_path: str) -> str:
        return hashlib.sha256(file_path.encode()).hexdigest()[:16]

    # ── PDF parsing ──────────────────────────────────────────

    async def _parse_pdf(self, file_path: str) -> List[str]:
        """
        PDF 多模态解析:
          1. 提取文字页面
          2. 如果页面包含图片 / 表格，调用 LLM 视觉理解
        """
        texts: List[str] = []
        try:
            from PyPDF2 import PdfReader

            reader = PdfReader(file_path)
            
            # 提取文本
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    texts.append(f"[页面 {page_num + 1}]\n{page_text.strip()}")
            
            # 获取文档元数据
            if reader.metadata:
                if reader.metadata.title:
                    texts.insert(0, f"文档标题: {reader.metadata.title}")
                if reader.metadata.author:
                    texts.insert(1, f"作者: {reader.metadata.author}")
                
        except Exception as e:
            logger.warning(f"PDF text extraction failed: {e}")
            texts.append(f"[PDF 解析失败] {file_path}")

        # 如果纯文本提取失败或内容过少，使用视觉回退
        if not texts or all(len(t.strip()) < 50 for t in texts):
            texts = await self._pdf_vision_fallback(file_path)

        return texts

    async def _pdf_vision_fallback(self, file_path: str) -> List[str]:
        """当 PDF 纯文本提取失败时，使用 LLM 视觉能力"""
        try:
            from pdf2image import convert_from_path

            images = convert_from_path(file_path, dpi=150, first_page=1, last_page=5)
            texts: List[str] = []
            for idx, img in enumerate(images):
                description = await self._describe_image_with_llm(img)
                texts.append(f"[图片页面 {idx + 1}]\n{description}")
            return texts
        except Exception as e:
            logger.warning(f"PDF vision fallback failed: {e}")
            return [f"[PDF 视觉解析失败] {file_path}"]

    # ── image parsing ────────────────────────────────────────

    async def _parse_image(self, file_path: str) -> List[str]:
        """图片解析: OCR + LLM 视觉理解"""
        texts: List[str] = []
        
        # OCR 提取文字
        ocr_text = self._ocr(file_path)
        if ocr_text.strip():
            texts.append(f"[OCR 文字]\n{ocr_text}")

        # LLM 视觉描述
        from PIL import Image
        img = Image.open(file_path)
        description = await self._describe_image_with_llm(img)
        texts.append(f"[视觉描述]\n{description}")
        
        return texts

    @staticmethod
    def _ocr(file_path: str) -> str:
        try:
            import pytesseract
            from PIL import Image
            return pytesseract.image_to_string(Image.open(file_path), lang="chi_sim+eng")
        except Exception as e:
            logger.warning(f"OCR failed: {e}")
            return ""

    @retry_on_failure(max_attempts=2, backoff_factor=1.0)
    async def _describe_image_with_llm(self, image: Any) -> str:
        """调用 LLM 多模态能力描述图片内容"""
        import base64
        import io

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        messages = [
            SystemMessage(content="你是一个专业的文档分析助手，请详细描述图片中的内容，包括文字、表格、图表信息。"),
            HumanMessage(content=[
                {"type": "text", "text": "请描述这张图片的所有内容："},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]),
        ]
        resp = await self._llm.ainvoke(messages)
        return resp.content

    # ── table parsing ────────────────────────────────────────

    async def _parse_table(self, file_path: str) -> List[str]:
        """表格解析: CSV / Excel → 结构化文本"""
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".csv":
                return self._parse_csv(file_path)
            else:
                return self._parse_excel(file_path)
        except Exception as e:
            logger.warning(f"Table parsing failed: {e}")
            return [f"[表格解析失败] {file_path}"]

    @staticmethod
    def _parse_csv(file_path: str) -> List[str]:
        import csv
        texts: List[str] = []
        with open(file_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            rows: List[str] = []
            for row in reader:
                rows.append(" | ".join(f"{h}: {row.get(h, '')}" for h in headers))
            
            if rows:
                # 分批处理大表格
                for i in range(0, len(rows), 20):
                    batch = rows[i : i + 20]
                    texts.append(f"表头: {' | '.join(headers)}\n" + "\n".join(batch))
            else:
                texts.append(f"表头: {' | '.join(headers)}\n[空表格]")
        
        return texts or ["[空 CSV]"]

    @staticmethod
    def _parse_excel(file_path: str) -> List[str]:
        try:
            import openpyxl
            wb = openpyxl.load_workbook(file_path, read_only=True)
            texts: List[str] = []
            
            for sheet in wb.worksheets:
                rows = list(sheet.iter_rows(values_only=True))
                if not rows:
                    continue
                
                headers = [str(c) if c else "" for c in rows[0]]
                data_rows: List[str] = []
                
                for row in rows[1:]:
                    data_rows.append(" | ".join(
                        f"{headers[j]}: {row[j]}" if j < len(headers) else str(row[j])
                        for j in range(len(row))
                    ))
                
                # 分批处理大表格
                for i in range(0, len(data_rows), 20):
                    batch = data_rows[i : i + 20]
                    texts.append(f"工作表: {sheet.title}\n表头: {' | '.join(headers)}\n" + "\n".join(batch))
            
            return texts or ["[空 Excel]"]
        except Exception as e:
            logger.warning(f"Excel parsing failed: {e}")
            return [f"[Excel 解析失败] {file_path}"]

    # ── text / markdown ──────────────────────────────────────

    @staticmethod
    def _parse_text(file_path: str) -> List[str]:
        with open(file_path, encoding="utf-8") as f:
            content = f.read()
        
        # Markdown 特殊处理
        if file_path.lower().endswith(".md"):
            return DocParserAgent._parse_markdown(content)
        
        return [content]

    @staticmethod
    def _parse_markdown(content: str) -> List[str]:
        """解析 Markdown，按标题分割"""
        sections = []
        current_section = []
        current_title = "引言"
        
        for line in content.split("\n"):
            # 检测标题
            match = re.match(r'^(#{1,6})\s+(.+)', line)
            if match:
                if current_section:
                    sections.append(f"## {current_title}\n{''.join(current_section)}")
                current_title = match.group(2)
                current_section = []
            else:
                current_section.append(line + "\n")
        
        if current_section:
            sections.append(f"## {current_title}\n{''.join(current_section)}")
        
        return sections or [content]

    # ── Smart Chunking ──────────────────────────────────────

    def _smart_chunking(
        self,
        texts: List[str],
        doc_id: str,
        doc_type: DocType,
        source: str,
    ) -> List[DocumentChunk]:
        """
        智能分块算法:
          1. 按段落和句子边界分割
          2. 保持语义完整性
          3. 动态调整块大小
          4. 添加上下文关联
        """
        chunks: List[DocumentChunk] = []
        idx = 0
        current_chunk = ""
        context_stack: List[str] = []

        for text in texts:
            # 按段落分割
            paragraphs = self.PARAGRAPH_SEPARATORS.split(text)
            
            for para in paragraphs:
                para = para.strip()
                if not para:
                    continue
                
                # 如果当前块加上新段落超过最大限制，先输出当前块
                if len(current_chunk) + len(para) > self.MAX_CHUNK_SIZE and current_chunk:
                    chunks.append(self._create_chunk(
                        current_chunk.strip(),
                        doc_id,
                        idx,
                        doc_type,
                        source,
                        context_stack.copy(),
                    ))
                    idx += 1
                    current_chunk = ""
                    # 保留最后一段上下文
                    context_stack = context_stack[-2:]
                
                # 添加当前段落到上下文
                context_stack.append(para[:50] + "...")
                if len(context_stack) > 3:
                    context_stack.pop(0)
                
                # 添加段落到当前块
                if current_chunk:
                    current_chunk += "\n\n"
                current_chunk += para
        
        # 输出剩余内容
        if current_chunk:
            chunks.append(self._create_chunk(
                current_chunk.strip(),
                doc_id,
                idx,
                doc_type,
                source,
                context_stack.copy(),
            ))
        
        return chunks

    def _create_chunk(
        self,
        content: str,
        doc_id: str,
        chunk_index: int,
        doc_type: DocType,
        source: str,
        context_stack: List[str],
    ) -> DocumentChunk:
        """创建文档块，添加元数据"""
        metadata = {
            "source": source,
            "char_length": len(content),
            "context_preview": context_stack,
        }
        return DocumentChunk(
            content=content,
            doc_id=doc_id,
            chunk_index=chunk_index,
            doc_type=doc_type,
            metadata=metadata,
        )

    # ── Metadata Enrichment ──────────────────────────────────

    def _enrich_metadata(self, chunks: List[DocumentChunk], title: str) -> List[DocumentChunk]:
        """
        丰富文档块元数据:
          1. 添加标题信息
          2. 添加位置信息
          3. 添加语义标签
        """
        enriched_chunks = []
        
        for i, chunk in enumerate(chunks):
            new_metadata = chunk.metadata.copy()
            new_metadata.update({
                "document_title": title,
                "chunk_number": i + 1,
                "total_chunks": len(chunks),
                "is_first": i == 0,
                "is_last": i == len(chunks) - 1,
            })
            
            # 添加语义标签
            semantic_tags = self._extract_semantic_tags(chunk.content)
            if semantic_tags:
                new_metadata["semantic_tags"] = semantic_tags
            
            enriched_chunks.append(DocumentChunk(
                content=chunk.content,
                doc_id=chunk.doc_id,
                chunk_index=chunk.chunk_index,
                doc_type=chunk.doc_type,
                metadata=new_metadata,
            ))
        
        return enriched_chunks

    @staticmethod
    def _extract_semantic_tags(content: str) -> List[str]:
        """从内容中提取语义标签"""
        tags = []
        
        # 检测问题类型内容
        if re.search(r'(什么是|什么叫|定义|概念)', content):
            tags.append("definition")
        
        # 检测列表/步骤
        if re.search(r'(步骤|流程|首先|其次|最后|第[一二三四五六七八九十]步)', content):
            tags.append("procedure")
        
        # 检测表格数据
        if re.search(r'^\|.*\|$', content, re.MULTILINE):
            tags.append("table")
        
        # 检测代码
        if re.search(r'```[\s\S]*```', content):
            tags.append("code")
        
        return tags

    # ── Legacy simple chunking (kept for reference) ──────────

    def _chunk_texts(
        self,
        texts: List[str],
        doc_id: str,
        doc_type: DocType,
        source: str,
    ) -> List[DocumentChunk]:
        """简单的固定大小分块（保留兼容）"""
        chunks: List[DocumentChunk] = []
        idx = 0
        for text in texts:
            start = 0
            while start < len(text):
                end = start + self.DEFAULT_CHUNK_SIZE
                content = text[start:end]
                if content.strip():
                    chunks.append(DocumentChunk(
                        content=content.strip(),
                        doc_id=doc_id,
                        chunk_index=idx,
                        doc_type=doc_type,
                        metadata={"source": source, "char_start": start, "char_end": end},
                    ))
                    idx += 1
                start = end - self.DEFAULT_CHUNK_OVERLAP
        return chunks
