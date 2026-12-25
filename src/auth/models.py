"""
auth/models.py — Data contracts for the authentication & authorization system.

These are pure Pydantic schemas. No logic lives here — just shapes.
Every other file in the system will import from here.

Key concepts:
  - Role      : What CAN this user do? (admin vs employee)
  - Department: What GROUP does this user belong to?
  - UserContext: The single object passed around to represent "who is asking?"
"""

from enum import Enum
from typing import List
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums — Edit these to match your actual company structure
# ---------------------------------------------------------------------------

class Role(str, Enum):
    """
    The role of the user in the system.

    - ADMIN    : Can upload documents, tag them with departments,
                 and query the ENTIRE knowledge base with no filters.
    - EMPLOYEE : Can only query documents that belong to their
                 department(s). Cannot upload.
    """
    ADMIN    = "admin"
    EMPLOYEE = "employee"


class Department(str, Enum):
    """
    All departments that exist in your company.

    GENERAL is a special department — documents tagged GENERAL are
    accessible to ALL employees regardless of their department.
    Think of it as the company-wide noticeboard.

    Add or remove departments here to match your org structure.
    """
    GENERAL     = "general"
    HR          = "hr"
    ENGINEERING = "engineering"
    FINANCE     = "finance"
    SALES       = "sales"
    LEGAL       = "legal"


# ---------------------------------------------------------------------------
# UserContext — The object that travels through the whole system
# ---------------------------------------------------------------------------

class UserContext(BaseModel):
    """
    Represents the identity of the person making a request.

    This object is created once per HTTP request (in main.py) and then
    passed through the LangGraph pipeline via config["configurable"].
    Every node that needs to know "who is asking?" reads from here.

    Fields:
        user_id   : Unique identifier for the user (from your DB or JWT).
        username  : Human-readable name, used for logging.
        role      : Role.ADMIN or Role.EMPLOYEE.
        department: The department this user belongs to.
        allowed_departments: The full list of departments this user can
                             query. Computed automatically:
                             - Admins get ALL departments.
                             - Employees get their own + GENERAL.
    """
    user_id             : str
    username            : str
    role                : Role
    department          : Department
    allowed_departments : List[Department] = Field(default_factory=list)

    def model_post_init(self, __context) -> None:
        """
        Auto-populate allowed_departments after the model is created.

        You never need to set this manually — it's derived from role + department.
        This runs automatically after __init__.
        """
        if not self.allowed_departments:
            if self.role == Role.ADMIN:
                # Admins can see everything — all departments
                self.allowed_departments = list(Department)
            else:
                # Employees see their own department + the general pool
                self.allowed_departments = list({
                    self.department,
                    Department.GENERAL
                })


# ---------------------------------------------------------------------------
# Usage examples (not executed, just for your understanding)
# ---------------------------------------------------------------------------
#
# An HR employee:
#   ctx = UserContext(user_id="u1", username="Alice", role=Role.EMPLOYEE, department=Department.HR)
#   ctx.allowed_departments  →  [Department.HR, Department.GENERAL]
#
# An admin:
#   ctx = UserContext(user_id="u2", username="Bob", role=Role.ADMIN, department=Department.ENGINEERING)
#   ctx.allowed_departments  →  [all 6 departments]
#
# An engineering employee:
#   ctx = UserContext(user_id="u3", username="Carol", role=Role.EMPLOYEE, department=Department.ENGINEERING)
#   ctx.allowed_departments  →  [Department.ENGINEERING, Department.GENERAL]
