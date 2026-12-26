After I change a user's name with `UserStore.update`, calling `UserStore.get` for the same user
still returns the old name. Restarting the process "fixes" it. Creating and deleting users works.
