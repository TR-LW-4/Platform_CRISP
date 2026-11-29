Snapshots of the interface. These files are not compiled.

original/
  Workbench and App before the yard player was added.
  Restore: copy App.tsx onto src/App.tsx, copy Workbench.tsx onto src/pages/Workbench.tsx, delete src/demo/.

sidebar/
  Yard as its own sidebar page.
  Restore: copy App.tsx onto src/App.tsx, copy demo/ onto src/demo/, and use src/pages/Workbench.tsx from original/ so the player is not also embedded.

The live interface embeds the player under the benchmark summary on Test workbench.
Live files: src/demo/YardPage.tsx, src/demo/yard.css, src/pages/Workbench.tsx, src/App.tsx.
