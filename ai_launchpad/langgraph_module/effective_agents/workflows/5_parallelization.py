"""
Parallelization — Running Independent Tasks Concurrently

A pattern that runs multiple independent tasks in parallel to reduce overall processing time.

Example: LinkedIn post generation workflow
    START ──┬── generate_post     (generate post text)
            ├── generate_image_prompt → generate_image → save_image  (image generation)
            └── generate_hashtags (generate hashtags)
            └──────────────────── create_preview (generate HTML preview)

The three tasks start at the same time, and once they all complete, the preview is generated.

## Key Concepts
1. Reduced latency: running independent tasks in parallel shortens the overall processing time.
2. Breadth: approaching from multiple angles at once yields richer results.
3. Image generation: uses the Google Imagen API to generate images alongside Gemini (a dall-e-3 alternative)

⚠️  Note: image generation (Imagen) may require separate API activation.
    If image generation fails, the preview is generated with text only.

## How to Run
    uv run python workflows/5_parallelization.py
"""
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from typing import Annotated
from langchain_core.messages import SystemMessage, AIMessage, HumanMessage
from langgraph.graph import StateGraph, add_messages, END, START
from PIL import Image as PILImage
from io import BytesIO
import requests
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    temperature=0.1,
)

print("=" * 50)
print("  📌 Parallelization: LinkedIn Post + Image + Hashtags")
print("  Three tasks run concurrently")
print("=" * 50)


#################################
# State
#################################

class WorkflowState(BaseModel):
    """Parallel workflow state"""
    messages: Annotated[list, add_messages] = []
    image_prompt: str | None = None      # Prompt for image generation
    image_url: str | None = None         # URL of the generated image
    image_data: bytes | None = None      # Image binary
    image_filename: str | None = None    # Saved file name
    post: str | None = None              # Post text
    hashtags: str | None = None          # Hashtags


#################################
# Parallel Task 1: Generate Post Text
#################################

def generate_post(state: WorkflowState):
    """Generate LinkedIn post text (runs in parallel)"""
    print("\n[Parallel 1] Generating post text...")
    system_prompt = SystemMessage(content="""
    You are a LinkedIn content creator specializing in AI topics.

    Requirements:
    - 150-300 words
    - Conversational, professional tone
    - Start with a hook
    - Short 1-2 sentence paragraphs
    - End with a call-to-action
    - No title

    Respond with post text only.
    """)
    response = llm.invoke([system_prompt] + state.messages)
    print(f"✅ Post text complete ({len(response.text)} chars)")
    return {"post": response.text}


#################################
# Parallel Task 2: Image Generation (Prompt → Image → Save)
#################################

def generate_image_prompt(state: WorkflowState):
    """Generate an optimized prompt for image generation (runs in parallel)"""
    print("\n[Parallel 2] Generating image prompt...")
    last_message = state.messages[-1]
    context = last_message.content if isinstance(last_message, HumanMessage) else ""

    prompt = HumanMessage(content=f"""
    Create a professional LinkedIn image prompt for this topic:

    Topic: {context}

    Requirements:
    - Clean, modern, professional aesthetic
    - No text in the image
    - Works well as a LinkedIn thumbnail
    - Maximum 400 characters

    Respond with the image prompt only.
    """)
    response = llm.invoke([prompt])
    print(f"✅ Image prompt generation complete")
    return {"image_prompt": response.text}

def generate_image(state: WorkflowState):
    """Generate the actual image from the image prompt"""
    print("\n[Image] Generating...")
    if not state.image_prompt:
        return {}

    try:
        # Use Google Gemini's image generation API
        from google import genai
        genai_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

        response = genai_client.models.generate_images(
            model="imagen-4.0-generate-001",
            prompt=state.image_prompt,
            config={"number_of_images": 1}
        )

        if response.generated_images:
            image_data = response.generated_images[0].image.image_bytes
            print("✅ Image generation complete")
            return {"image_data": image_data, "image_url": "generated_locally"}
        else:
            print("⚠️  No image generation result, skipping")
            return {}
    except Exception as e:
        print(f"⚠️  Image generation failed ({e}), generating preview with text only")
        return {}

def save_image(state: WorkflowState):
    """Save the generated image to a file"""
    if state.image_data:
        image = PILImage.open(BytesIO(state.image_data))
        filename = "generated_image.png"
        image.save(filename)
        print(f"✅ Image saved: {filename}")
        return {"image_filename": filename}
    return {}


#################################
# Parallel Task 3: Generate Hashtags
#################################

def generate_hashtags(state: WorkflowState):
    """Generate relevant hashtags (runs in parallel)"""
    print("\n[Parallel 3] Generating hashtags...")
    last_message = state.messages[-1]
    context = last_message.content if isinstance(last_message, HumanMessage) else ""

    prompt = HumanMessage(content=f"""
    Generate 3 relevant LinkedIn hashtags for this topic: {context}

    Requirements:
    - Popular and relevant
    - 1-3 hashtags only

    Respond with hashtags only (e.g. #AI #Technology #Innovation).
    """)
    response = llm.invoke([prompt])
    print(f"✅ Hashtag generation complete: {response.text}")
    return {"hashtags": response.text}


#################################
# Merging Results: Generate HTML Preview
#################################

def create_preview(state: WorkflowState):
    """Combine post + image + hashtags to generate an HTML preview"""
    print("\n[Merge] Generating HTML preview...")
    try:
        hashtags = [h for h in (state.hashtags or "").split(" ") if h.startswith("#")]

        # Determine the image source
        img_src = state.image_filename or state.image_url or ""
        img_tag = f'<img src="{img_src}" alt="Cover image" class="cover-image">' if img_src else ""

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Post Preview</title>
    <style>
        body {{ font-family: -apple-system, sans-serif; max-width: 600px; margin: 20px auto; padding: 20px; }}
        .cover-image {{ width: 100%; border-radius: 8px; margin-bottom: 20px; }}
        .post-text {{ font-size: 16px; color: #333; white-space: pre-wrap; margin-bottom: 20px; }}
        .hashtags {{ font-size: 15px; color: #0073b1; }}
        .hashtag {{ margin-right: 8px; }}
    </style>
</head>
<body>
    {img_tag}
    <div class="post-text">{state.post}</div>
    <div class="hashtags">{"".join(f'<span class="hashtag">{h}</span>' for h in hashtags)}</div>
</body>
</html>"""

        with open("post_preview.html", "w", encoding="utf-8") as f:
            f.write(html_content)

        print("✅ HTML preview saved: post_preview.html")
        return {"messages": [AIMessage(content="Preview created: post_preview.html")]}
    except Exception as e:
        print(f"❌ Preview generation failed: {e}")
        return {}


#################################
# Graph Construction — Parallel Execution
#################################

builder = StateGraph(WorkflowState)

builder.add_node(generate_post)
builder.add_node(generate_image_prompt)
builder.add_node(generate_image)
builder.add_node(save_image)
builder.add_node(generate_hashtags)
builder.add_node(create_preview)

# From START, 3 nodes start simultaneously (in parallel)
builder.add_edge(START, "generate_post")
builder.add_edge(START, "generate_image_prompt")
builder.add_edge(START, "generate_hashtags")

# Image chain: prompt → generate → save
builder.add_edge("generate_image_prompt", "generate_image")
builder.add_edge("generate_image", "save_image")

# All three branches merge into create_preview
builder.add_edge("save_image", "create_preview")
builder.add_edge("generate_post", "create_preview")
builder.add_edge("generate_hashtags", "create_preview")

builder.add_edge("create_preview", END)

graph = builder.compile()

# Run
topic = "Most AI integrations fail because of overcomplication. AI workflows solve most problems with more reliability and control."
print(f"\nTopic: {topic}")

response = graph.invoke(WorkflowState(messages=[topic]))

print("\n" + "=" * 50)
print("  📄 Final Result")
print("=" * 50)
print(f"\n[Post]\n{response['post']}")
print(f"\n[Hashtags] {response['hashtags']}")
print(f"\n[Image Prompt] {response['image_prompt']}")
