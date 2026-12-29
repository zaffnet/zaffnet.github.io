# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Personal portfolio and blog site for Zafarullah Mahmood, built with Jekyll and deployed to Cloudflare Pages by `.github/workflows/deploy.yml`, at zafarmahmood.com.

## Build & Serve

**Prerequisites**: Ruby 3.4+ (pinned in `.ruby-version`) and Bundler 2.x. Install Ruby via [rbenv](https://github.com/rbenv/rbenv) or [mise](https://mise.jdx.dev/) — do not use macOS system Ruby.

```bash
# Install dependencies (use vendor/bundle to isolate from system gems)
bundle config set --local path vendor/bundle
MAKEFLAGS="CXX=clang++" bundle install

# Serve locally with live reload at http://localhost:4000
bundle exec jekyll serve --livereload
```

### Common installation issues

- **`sass-embedded` or `google-protobuf` fails**: These ship platform-specific native binaries. `Gemfile.lock` already covers macOS and common Linux platforms. If yours is missing from its `PLATFORMS` list, run `bundle lock --add-platform <platform>`, then `bundle install` again.
- **`nokogiri` build fails**: Needs libxml2/libxslt. On macOS: `brew install libxml2 libxslt`. Usually the pre-built native gem works without this.
- **`eventmachine` build fails (CXX=false)**: Ruby 3.4.8 via rbenv may be compiled with `CXX=false`, causing eventmachine's native extension to fail (`make: *** [binder.o] Error 1`). Fix: `MAKEFLAGS="CXX=clang++" bundle install`. The MAKEFLAGS prefix is only needed during `bundle install`; `bundle exec jekyll serve` works without it once gems are compiled.

## Blog Post Conventions

Posts use this frontmatter structure:

```yaml
layout: post
title: "Title"
desc: "Short description"
keywords: "comma, separated, keywords"
date: YYYY-MM-DD 00:00:00 +0000
lastmod: YYYY-MM-DD 00:00:00 +0000
comments: true
permalink: slug-without-slashes
```

Posts support Mermaid diagram blocks (` ```mermaid `) and MathJax notation. The writing style is conversational and uses humor.
