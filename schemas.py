from typing import List, Optional

from pydantic import BaseModel, Field, HttpUrl


# class Claim(BaseModel):
#     """A single factual claim extracted from the blog post"""

#     text: str = Field(description="The factual claim extracted from the blog.")
#     verified: Optional[bool] = Field(default=None, description="Verification status. None if not yet verified.")
#     evidence_url: Optional[HttpUrl] = Field(default=None, description="URL of supporting or contradicting evidence.")
#     confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence score for the verification.")


# class ReflectedPost(BaseModel):
#     """Reflection output produced before revision"""

#     post: str = Field(description="Original blog post submitted for reflection.")
#     claims: List[str] = Field(default_factory=list, description="List of factual claims extracted from the blog.")
#     missing_topic: List[str] = Field(default_factory=list, description="Important technical topics that should be included.")
#     search_queries: List[str] = Field(default_factory=list, description="Targeted search queries used to verify claims.")

# class RevisedPost(BaseModel):
#     """Final fact-checked technical blog."""

#     revised_post: str = Field(description="Updated blog after incorporating verified facts")
#     corrected_claims: List[str] = Field(default_factory=list, description="Claims that were modified because they were inaccurate.")
#     added_topics: List[str] = Field(description="Topics added during revision.")
#     references: List[HttpUrl] = Field(description="Evidence sources cited in the revised blog")

# Building block
class Claim(BaseModel):
    text: str = Field(description="The factual claim extracted from the blog.")
    verified: Optional[bool] = Field(default=None, description="Verification status. None if not yet verified.")
    evidence_url: Optional[HttpUrl] = Field(default=None, description="URL of supporting or contradicting evidence.")
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0, description="Confidence score for the verification.")

# Verbal memory unit (NEW — this was missing)
class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous")

# Draft output — produced by the Actor
class ReflectedPost(BaseModel):
    post: str = Field(description="Detailed blog post content (~250 words). For revisions, include numerical citations [1], [2].")
    claims: List[Claim] = Field(default_factory=list, description="List of factual claims extracted from the blog.")
    reflection: Reflection = Field(description="Your reflection on the initial blog post.")
    search_queries: List[str] = Field(default_factory=list, description="search for evidence for factual correctness of the post.")

# Revised output — produced by the Revisor
# Inherits everything from ReflectedPost + adds references
class RevisedPost(ReflectedPost):
    references: List[HttpUrl] = Field(default_factory=list, description="Evidence sources cited in the revised blog")

    


