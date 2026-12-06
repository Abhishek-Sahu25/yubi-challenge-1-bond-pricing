from hypothesis import settings

# derandomize => identical examples every run (determinism is a stated invariant)
settings.register_profile("ci", derandomize=True, max_examples=300, deadline=None)
settings.load_profile("ci")
