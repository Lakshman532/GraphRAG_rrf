"""
GraphRAG Assistant
Conversational interface for Parallel and Distributed Computing.
"""

import asyncio
import sys
import time
from pathlib import Path

import chainlit as cl

# Add project root to Python path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.chatbot import CDERChatbot
import logging

logger = logging.getLogger(__name__)
import threading

initialization_lock = threading.Lock()


def initialize_chatbot():
    """Prevent overlapping backend initialization."""
    with initialization_lock:
        logger.info("Initializing chatbot safely...")
        return CDERChatbot()
    
@cl.on_chat_start
async def start():
    """Initialize chatbot once per chat session."""

    status = cl.Message(
        content="Preparing your knowledge assistant..."
    )
    await status.send()

    try:
        chatbot = await asyncio.to_thread(initialize_chatbot)

        cl.user_session.set("chatbot", chatbot)

        status.content = (
            "## Welcome to GraphRAG Assistant\n\n"
            "Ask questions about parallel and distributed "
            "computing using your indexed textbooks.\n\n"
            "**Try asking:**\n\n"
            "- What is parallel computing?\n"
            "- How does MapReduce work?\n"
            "- Explain shared memory and message passing.\n"
            "- What is Amdahl's Law?"
        )

        await status.update()

        logger.info("Frontend initialized successfully")

    except Exception:
        logger.exception("Frontend initialization failed")

        status.content = (
            "Unable to initialize the assistant. "
            "Please check the backend connection and restart."
        )

        await status.update()


@cl.on_message
async def on_message(message: cl.Message):
    """Process questions using hybrid retrieval."""

    chatbot = cl.user_session.get("chatbot")

    if chatbot is None:
        await cl.Message(
            content="Assistant unavailable. Please start a new chat."
        ).send()
        return

    query = message.content.strip()

    if not query:
        await cl.Message(
            content="Please enter a question."
        ).send()
        return

    status = cl.Message(
        content="Searching textbooks and preparing your answer..."
    )
    await status.send()

    try:
        start_time = time.perf_counter()

        # Run backend without blocking the interface
        result = await asyncio.to_thread(
            chatbot.process_query,
            query,
            "hybrid"
        )

        elapsed = time.perf_counter() - start_time

        answer = result.get("answer", "")
        metadata = result.get("metadata", {})

        citations = metadata.get("citations", [])
        retrieved_sources = metadata.get("retrieved_sources", [])
        retrieval = metadata.get("retrieval", {})
        generation = metadata.get("generation", {})

        tokens = generation.get("tokens_used", {})

        # Format answer
        response = answer

        if metadata.get("calculation"):
            response += "\n\n_Calculated locally from your inputs._"
        if citations or retrieved_sources:
            response += "\n\n---\n\n"

        if citations:
            response += "**Cited sources**\n\n"
            response += " · ".join(citations)

        if retrieved_sources:
            response += "\n\n**Retrieved sources**\n\n"
            response += " · ".join(retrieved_sources)

        # Prepare optional performance details
        retrieval_time = retrieval.get("latency_ms", 0)
        generation_time = generation.get("latency_ms", 0)

        details = (
            f"Total response time: {elapsed:.2f} seconds\n\n"
            f"Retrieval time: {retrieval_time:.0f} ms\n\n"
            f"Generation time: {generation_time / 1000:.2f} seconds\n\n"
            f"Raw chunks retrieved: "
            f"{retrieval.get('chunks_retrieved', 0)}\n\n"
            f"Total tokens: {tokens.get('total', 0)}"
        )

        for label, passage in metadata.get("evidence", {}).items():
            details += f"\n\n**{label}**\n\n{passage}"

        metrics = cl.Text(
            name="Response details",
            content=details,
            display="side"
        )

        response += "\n\nResponse details"

        status.content = response
        status.elements = [metrics]

        await status.update()

        logger.info(
            f"Question processed in {elapsed:.2f} seconds"
        )

    except Exception:
        logger.exception("Question processing failed")

        status.content = (
            "I couldn't generate an answer. "
            "Check the server log for details."
        )

        await status.update()


@cl.on_chat_end
async def end():
    """Release database connections."""

    chatbot = cl.user_session.get("chatbot")

    if chatbot:
        try:
            await asyncio.to_thread(chatbot.close)
            logger.info("Chat session closed")

        except Exception:
            logger.exception("Chatbot cleanup failed")