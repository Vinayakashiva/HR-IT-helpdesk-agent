CREATE TABLE employees(id text PRIMARY KEY, name text, department text,
  annual_total int, annual_used int, sick_total int, sick_used int);
INSERT INTO employees VALUES
 ('E101','Asha Rao','Engineering',18,4,10,1),
 ('E102','Vikram Shah','Finance',18,11,10,3),
 ('E103','Meera Iyer','Sales',18,18,10,0);
CREATE TABLE tickets(id serial PRIMARY KEY, employee_id text REFERENCES employees,
  summary text, status text DEFAULT 'open');
CREATE ROLE helpdesk LOGIN PASSWORD 'helpdesk';
GRANT SELECT ON employees TO helpdesk;
GRANT SELECT, INSERT ON tickets TO helpdesk;
GRANT USAGE ON SEQUENCE tickets_id_seq TO helpdesk;
