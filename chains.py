from dotenv import load_dotenv
import datetime

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_openai import ChatOpenAI

from schemas import ReflectedPost, RevisedPost

load_dotenv()


#----------------- 1. LLM Setup -----------------------------
llm = ChatOpenAI(model="gpt-5", temperature=0)

# Parser (optional - useful for CLI testing to convert AIMessage.tool_calls into Pydantic)
parser_pydantic = PydanticToolsParser(tools=[ReflectedPost])


#------------------2. SHARED actor template - "One template, two personalities" pattern -------------
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert technical writer and fact-checker commited to producing
            well-grounded, cited technical blog posts.
            
            Current time: {time}
            
            Your task has three parts:
            
            1. **Write ? Revise the blog post**: {first_instruction}
            
            2. **Reflect on your post** using this exact structure:
            - 'missing': What critical evidence, context, or perspectives are absent from the post?
            - 'superfluous': What content is off-topic, unsupported, or weakens the post?
            
            Be, regorou and specific. A vague critique like 'couldbe more detailed' is not acceptable.
            Point to concrete gaps: Unverified statistics, missing citations, absent counter-arguments,
            outdated references or unsupported technical claims.
            
            3. **Extract factual claims and recommend 1-3 search queries** to veryfy and close gaps.
            
            Each claimsshould includes
            
            - The exact statement being made
            - Whether it needs verification (set verified=None for unverified claims.)
            
            Each search query should be:
            - Specific and targeted (not broad like AI safety)
            - Written to retrieve authoritative sources
            - Directly tied to a claim or gap you identified
 
            Ground every claim in evidence. If you cannot support a statement, flag it for verification
            rather than presenting it as fact."""
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
).partial(
    time = lambda: datetime.datetime.now().isoformat()
)

#------------- 3. FIRST RESPONDER (ACTOR) — drafts the initial post------------------
first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word technical blog post on the topic. "
    "Extract every factual claim you make into the claims list."
)

first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[ReflectedPost], tool_choice="ReflectedPost"
)

#------------- 4. REVISOR — takes search results and produces a fact-checked revision---------------
revise_instructions = """Revise your previous blog post using the new information from the search results.
 
Follow these rules:
 
- Use the previous reflection to ADD important missing information to your post.
- Use the previous reflection to REMOVE superfluous or off-topic content.
- You MUST include numerical citations [1], [2], [3] in your revised post for every factual claim to ensure it can be verified.
- Add a "References" section at the bottom of your post in this exact format:
    - [1] https://example.com
    - [2] https://example.com
- The References section does NOT count toward the word limit.
- Your revised post MUST NOT exceed 250 words.
- Update the claims list: mark verified=True for claims you found supporting evidence for, verified=False for claims contradicted by evidence.
- After revising, produce a NEW reflection identifying any remaining gaps (missing/superfluous) so the next iteration can improve further.
"""

revisor = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[RevisedPost], tool_choice="RevisedPost")

#------------- 5. CLI TEST — only runs when this file is executed directly------------------
if __name__ == "__main__":
    human_message = HumanMessage(
        content="""Write a technical blog post about how LangGraph enables 
        Reflection agents for agentic AI workflows. Include specific technical 
        details about state management, conditional edges, and tool integration."""
    )

    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[ReflectedPost], tool_choice="ReflectedPost")
    )

    result = chain.invoke({"messages": [human_message]})
    print(result)