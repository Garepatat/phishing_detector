// Custom Marp engine to enable Mermaid diagrams in ```mermaid code blocks.
//
// Marp CLI will call this function and pass in { marp }, which wraps markdown-it.
// We attach the markdown-it-mermaid plugin so Mermaid graphs render during build.

module.exports = ({ marp }) => {
  // Lazy-require to keep startup fast
  let markdownItMermaid = require('markdown-it-mermaid');
  // Some builds export the plugin as .default
  if (markdownItMermaid.default) {
    markdownItMermaid = markdownItMermaid.default;
  }

  marp.use(markdownItMermaid);

  // Return the configured Marp instance so the engine
  // has a proper render() implementation.
  return marp;
};

