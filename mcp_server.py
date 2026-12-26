"""MCP server over Postgres. Only fixed, parameterized queries: the LLM never writes SQL."""
import os, psycopg
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("hr-postgres")

def query(sql, args):
    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=3) as conn:
            return conn.execute(sql, args).fetchone()
    except psycopg.OperationalError:
        raise RuntimeError("Employee database is unavailable. Try again later.") from None

def _normalize_id(employee_id: str) -> str:
    return "".join(ch for ch in employee_id.upper() if ch.isalnum())

@mcp.tool()
def get_leave_balance(employee_id: str) -> str:
    """Remaining annual and sick leave for an employee ID such as E102."""
    emp_id = _normalize_id(employee_id)
    r = query("SELECT name, annual_total-annual_used, sick_total-sick_used, department "
              "FROM employees WHERE id=%s", (emp_id,))
    if not r:
        return "No employee with that ID."
    return f"{r[0]} ({r[3]}): {r[1]} annual and {r[2]} sick leave days left."

@mcp.tool()
def create_ticket(employee_id: str, summary: str) -> str:
    """Create a mock IT/HR ticket. Use only when the user asks for one."""
    emp_id = _normalize_id(employee_id)
    if not query("SELECT 1 FROM employees WHERE id=%s", (emp_id,)):
        return "No employee with that ID."
    r = query("INSERT INTO tickets(employee_id, summary) VALUES (%s,%s) RETURNING id",
              (emp_id, summary[:200]))
    return f"Ticket T{r[0]} created."

if __name__ == "__main__":
    mcp.run()
