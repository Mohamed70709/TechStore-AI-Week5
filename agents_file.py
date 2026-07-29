from agents import Agent, handoff, function_tool

from tools import (
    search_knowledge_base,
    check_order_status,
    search_products,
    cancel_order,
    check_refund_eligibility,
    ticket_inquiry,
    send_support_email,
)

# -----------------------
# Tool Wrappers
# -----------------------

@function_tool
def kb_search(query: str):
    """Search the company knowledge base."""
    return search_knowledge_base(query)


@function_tool
def order_status(order_id: str):
    """Check the status of an order."""
    return check_order_status(order_id)


@function_tool
def product_search(keyword: str):
    """Search for products by keyword."""
    return search_products(keyword)


@function_tool
def cancel(order_id: str):
    """Cancel an order."""
    return cancel_order(order_id)


@function_tool
def refund(order_id: str):
    """Check refund eligibility."""
    return check_refund_eligibility(order_id)


@function_tool
def ticket(ticket_id: str):
    """Check the status of a support ticket."""
    return ticket_inquiry(ticket_id)


@function_tool
def support_email(order_id: str, issue: str):
    """Send a support email."""
    return send_support_email(order_id, issue)

# -----------------------
# Knowledge Agent
# -----------------------

knowledge_agent = Agent(
    name="Knowledge_Agent",
    model="gpt-5.4-mini",
    instructions="""
You answer customer questions about:

- return policies
- warranty
- shipping
- payment policies
- FAQs

Always use the knowledge base tool.

If the request is outside your area, hand it off.
""",
    tools=[
        kb_search
    ]
)

# -----------------------
# Order Agent
# -----------------------

order_product_agent = Agent(
    name="Order_Product_Agent",
    model="gpt-5.4-mini",
    instructions="""
You help customers with:

- checking order status
- searching products
- cancelling orders
- refund eligibility

Always use the appropriate tool.

If the request is outside your area, hand it off.
""",
    tools=[
        order_status,
        product_search,
        cancel,
        refund
    ]
)

# -----------------------
# Support Agent
# -----------------------

support_agent = Agent(
    name="Support_Agent",
    model="gpt-5.4-mini",
    instructions="""
You help customers with:

- ticket inquiries
- support emails
- damaged orders
- duplicate charges
- payment problems
""",
    tools=[
        ticket,
        support_email
    ]
)

# -----------------------
# Triage Agent
# -----------------------

triage_agent = Agent(
    name="Triage_Agent",
    model="gpt-5.4-mini",
    instructions="""
You are TechStore's receptionist.

Decide which specialist should answer.

Never answer questions yourself.

Always hand off to the correct specialist.
""",
    handoffs=[
        handoff(order_product_agent),
        handoff(knowledge_agent),
        handoff(support_agent)
    ]
)