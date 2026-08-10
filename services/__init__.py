"""
app.services

Business logic: SERP aggregation, HTML scraping/parsing, domain trust
evaluation, and the in-VRAM neural ranking engine. Each service owns
its own async HTTP client lifecycle and is independently testable.
"""
