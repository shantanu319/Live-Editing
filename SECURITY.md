# Security

Do not report secrets in a public issue. Contact the repository owner
privately with a minimal reproduction.

The original Python prototype committed an OpenAI API key in Git history. That
key must be treated as compromised and revoked. Removing the Python files from
the current tree does not remove the key from existing commits or forks.
