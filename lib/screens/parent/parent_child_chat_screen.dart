import 'package:flutter/material.dart';

import 'parent_conversation_screen.dart';

class ParentChildChatScreen extends StatelessWidget {
  const ParentChildChatScreen({super.key});

  @override
  Widget build(BuildContext context) => const ParentConversationScreen(withWarden: false);
}
