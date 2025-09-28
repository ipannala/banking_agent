from autogen_agentchat.agents import UserProxyAgent, AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import SelectorGroupChat
from autogen_core.tools import FunctionTool
from dotenv import load_dotenv
import os
import psycopg
import streamlit as st
import asyncio
import random
from typing import Optional
from autogen_agentchat.conditions import TextMentionTermination
from psycopg.rows import dict_row
import string

load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
database_connection = os.getenv("DATABASE_URL")

model = OpenAIChatCompletionClient(
    model = 'gpt-4o',
    temperature=0
)

conn = psycopg.connect(database_connection)
conn.autocommit = True  
cur = conn.cursor(row_factory=dict_row)

if "db_initialized" not in st.session_state:
    cur.execute("""
        CREATE TABLE IF NOT EXISTS public.customer_tickets (
            ticket_number varchar(8) PRIMARY KEY,
            status        text
        )
    """)
    cur.execute("TRUNCATE public.customer_tickets;")
    cur.executemany(  # <-- Option A upsert block here
        """
        INSERT INTO public.customer_tickets (ticket_number, status)
        VALUES (%s, %s)
        ON CONFLICT (ticket_number) DO UPDATE
            SET status = EXCLUDED.status
        """,
        [
            ("AcbErYuL", "In Progress"),
            ("vbWsdFcn", "Completed"),
            ("bnLRtgXc", "Pending"),
            ("ujSTZqkl", "In Progress"),
            ("KXCwhdfM", "Pending"),
        ]
    )
    st.session_state["db_initialized"] = True


def create_ticket() -> str:
    letters = string.ascii_letters
    while True:
        ticket_number = ''.join(random.choice(letters) for i in range(8))
        cur.execute("""
                    INSERT INTO public.customer_tickets (ticket_number, status)
                    VALUES (%s, %s)
                    ON CONFLICT (ticket_number) DO NOTHING
                    RETURNING ticket_number""",
             (ticket_number, "In Progress"),)
        row = cur.fetchone()
        if row:
         return row['ticket_number']    

create_ticket_tool = FunctionTool(create_ticket, name = "create_ticket", description = "Create a new ticket number and insert in table")

def retrieve_status(ticket_number:str) -> Optional[str]:
    cur.execute("""
                SELECT status from public.customer_tickets where ticket_number = %s""",
                (ticket_number,)
                )
    row = cur.fetchone()
    return row["status"] if row else None

retrieve_tool = FunctionTool(retrieve_status, name = "retrieve_status", description = "Retrieve status from database")

classifier_agent = AssistantAgent(
    name = "classifier_agent",
    model_client = model,
    system_message = (
    "Return EXACTLY one token: POSITIVE, NEGATIVE, or QUERY.\n"
    "Rules:\n"
    "- If the user asks for information, a status update, or help (e.g., contains '?', or words like what/when/how/can/status/ticket), return QUERY.\n"
    "- If the user expresses dissatisfaction (e.g., 'not working', 'error', 'frustrated', 'complaint') with no direct question, return NEGATIVE.\n"
    "- If the user offers praise or thanks, return POSITIVE.\n"
    "Examples:\n"
    "Q: What is the status of ticket ABC123? → QUERY\n"
    "Q: The app is not working and I’m upset. → NEGATIVE\n"
    "Q: Thanks for the quick fix! → POSITIVE\n"
    "Answer with only one of: POSITIVE, NEGATIVE, QUERY."        
    ))

positive_feedback_handler_agent = AssistantAgent(
    name = "positive_feedback_handler_agent",
    model_client = model,
    system_message = (
        "Only respond if the last classifier token is POSITIVE; otherwise reply SKIP.\n"
        "Thank the customer in one short paragraph. End with TERMINATE."
    )
    )

negative_feedback_handler_agent = AssistantAgent(
    name = "negative_feedback_handler_agent",
    model_client = model,
    tools = [create_ticket_tool],
    system_message = (
        "Only respond if the last classifier token is NEGATIVE; otherwise reply SKIP.\n"
        "First call create_ticket(no arguments) to generate ticket id and insert in database .\n"
        "Use exactly the id returned by the tool; do not reuse any ids mentioned earlier.\n"
        "Write a brief apology including the ticket id verbatim. End with TERMINATE."        
    ))

query_handler_agent = AssistantAgent(
    name = "query_handler_agent",
    model_client = model,
    tools = [retrieve_tool],
    system_message = (
        "Only respond if the last classifier token is QUERY; otherwise reply SKIP.\n"
        "Extract the 8-character ticket id from the user's text (e.g., AcbErYuL).\n"
        "Call retrieve_status with the 8-character ticket id. If found, reply 'Ticket <id> is <status>.'\n"
        "If not found, ask the user for the exact ticket number. End with TERMINATE.")
)

user_agent = UserProxyAgent(
    name = "user_agent",
    input_func=lambda prompt, token=None: "SKIP")

def selector_func(messages):
    last = messages[-1]
    src = getattr(last, "source", None)
    if src in (None, "", "system", "user_agent"):
        return "classifier_agent"
    if src == "classifier_agent":
        raw = last.to_text()
        tok = raw.strip().upper().split()[0].strip(".,!?:;\"'()[]{}")
        return {
            "POSITIVE": "positive_feedback_handler_agent",
            "NEGATIVE": "negative_feedback_handler_agent",
            "QUERY":    "query_handler_agent",
        }.get(tok, "classifier_agent")
    return None


team = SelectorGroupChat(
    [user_agent, classifier_agent, positive_feedback_handler_agent, negative_feedback_handler_agent, query_handler_agent],
    model_client = model,
    selector_func=selector_func,
    termination_condition=TextMentionTermination("TERMINATE")
)

def run_streamlit_app():
    user_input = st.text_input("Customer message")
    if st.button("Generate answer") and user_input:
        task = user_input
        result = asyncio.run(team.run(task=task))
        st.write(result.messages[-1].content)

if __name__ == "__main__":
    run_streamlit_app()



