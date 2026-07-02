# Sample Company FAQ Knowledge Base

## What is the goal of the assistant?
The assistant helps employees and students ask questions from uploaded documents. It provides grounded answers using retrieved document chunks and includes citations so users can inspect the source.

## Why are citations important?
Citations help users verify the answer, build trust, and reduce blind dependence on generated text. A citation connects the final response to a specific document and chunk.

## What documents are supported?
The system supports Markdown, text, PDF, and DOCX files. PDF and DOCX parsing require optional dependencies that are listed in the requirements file.

## What happens if the answer is not present?
If the relevant information is not present in the indexed documents, the assistant should say that the documents do not contain enough information instead of guessing.

## What can be improved in production?
Production improvements include authentication, role-based document access, persistent vector databases, observability, human feedback collection, prompt evaluation, and cost monitoring.
