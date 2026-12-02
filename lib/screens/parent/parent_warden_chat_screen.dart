import 'package:flutter/material.dart';

import 'parent_conversation_screen.dart';

/// Existing dashboard route, now backed by the stored warden conversation.
class ParentWardenChatScreen extends StatelessWidget {
  const ParentWardenChatScreen({super.key});

  @override
  Widget build(BuildContext context) => const ParentConversationScreen(withWarden: true);
}
