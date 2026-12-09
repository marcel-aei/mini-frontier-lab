"""The course's customer: a synthetic company generated from a seed, with its ground truth.

>>> from lab.customer import make_customer
>>> customer = make_customer(0)
>>> len(customer.chunks), customer.questions()[0].kind
"""

from lab.customer.company import (
    Chunk,
    Customer,
    Document,
    ErrorCode,
    Product,
    Question,
    Section,
    SupportChat,
    Workflow,
    answer_matches,
    make_customer,
)

__all__ = [
    "Chunk",
    "Customer",
    "Document",
    "ErrorCode",
    "Product",
    "Question",
    "Section",
    "SupportChat",
    "Workflow",
    "answer_matches",
    "make_customer",
]
