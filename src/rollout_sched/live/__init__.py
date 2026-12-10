"""Our design in a real RL training loop (Miles): the rollout process plans each step and tags its
requests (``plan``, ``history``, ``miles_rollout``); an SGLang plugin in every engine acts on the
tags (``engine_patch``). ``protocol`` fixes what passes between them."""
